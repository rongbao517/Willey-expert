# -*- coding: utf-8 -*-
"""
Grid-split unified evaluation v3 — DualRNN / AGG-DGRU / STGCN / GAT.
Changes vs v2:
  - DualRNN and GAT now use their Optuna best-trial hyperparameters.
  - Each model uses its own focal_gamma (v2 incorrectly used AGG_P's for all models).
  - STGCN has no Optuna run; params kept at manual defaults.
Results saved to grid_split_results/grid_split_v3.csv (does NOT overwrite v2).

Split: stratified 60/20/20 by binary label per grid (same seed=42 as v2).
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
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, balanced_accuracy_score, confusion_matrix,
)

# ── CONFIG ────────────────────────────────────────────────────────────────────
CSV_PATH   = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR   = '/home/b5by/zhirong.b5by/work/willey revise/grid_split_results'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED       = 42
MAX_EPOCHS = 300
PATIENCE   = 50
K_NBRS     = 8
T_EFF      = 32     # sequence length for DualRNN / AGG-DGRU
T_STGCN    = 48     # sequence length for STGCN (matches original)
T_GAT      = 48     # sequence length for GAT (matches original)

LABEL_MAP = {0: 0, 1: 1, 2: 1}
LAT_COL   = 'Latitude'
LON_CANDS = ['Longtitude', 'Longitude']
GRID_COL  = 'Grid ID'
MONTH_COL = 'month'
LABEL_COL = 'label'
SEQ_TC    = 'Traffic Congestion'
SEQ_DM    = 'Demand'
BIN_COL   = '_binary_label'

# DualRNN: Optuna best (trial #5, val_f1=1.0, time-split)
DUAL_P = dict(rnn_type='gru', hidden_size=64, num_layers=3, bidirectional=True,
              mlp_hidden=192, dropout=0.09117406501677668,
              lr=0.0007374699809816792, weight_decay=1.7874463256238412e-05,
              batch_size=256, focal_gamma=2.4060379177903557)

# AGG-DGRU: Optuna best (unchanged from v2)
AGG_P  = dict(d_model=128, rnn_type='lstm', hidden_size=64, num_layers=2,
              bidirectional=True, nhead=2, num_spatial_layers=2, dim_feedforward=192,
              dropout=0.17569616354472614, lr=0.0018146075082838495,
              weight_decay=3.670129882717633e-05, focal_gamma=1.288650461458149)

# STGCN: no Optuna run — kept at manual defaults
STGCN_P = dict(hidden_channels=64, static_hidden=32, num_blocks=2, dropout=0.3,
               lr=1e-3, weight_decay=1e-4, focal_gamma=2.0)

# GAT: Optuna best (trial #22, val_f1=0.7627, time-split)
GAT_P   = dict(hidden_channels=64, heads=8, num_layers=3,
               dropout=0.14142184366949975,
               lr=0.004988656801192917, weight_decay=5.080510203649947e-06,
               focal_gamma=0.48119784815030253)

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

# ── GRID SPLIT ────────────────────────────────────────────────────────────────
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

# ── PANEL BUILDER (shared by AGG-DGRU & STGCN) ───────────────────────────────
def build_panel(df, static_cols, static_scaler, tc_scaler, dm_scaler, T):
    lon_col   = resolve_lon(df)
    grid_info = df[[GRID_COL,LAT_COL,lon_col]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
    grid_ids  = grid_info[GRID_COL].tolist()
    gmap      = {g:i for i,g in enumerate(grid_ids)}
    months    = sorted(df[MONTH_COL].unique().tolist())
    mmap      = {m:i for i,m in enumerate(months)}
    M,N,D     = len(months), len(grid_ids), len(static_cols)

    X_dyn_np    = np.zeros((M,N,T,2),  dtype=np.float32)
    X_static_np = np.zeros((M,N,D),    dtype=np.float32)
    y_np        = np.full( (M,N), -1,  dtype=np.int64)

    static_raw = df[static_cols].apply(pd.to_numeric,errors='coerce') \
                    .replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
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

    coords  = grid_info[[LAT_COL,lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
    k_eff   = min(K_NBRS+1, N)
    _,neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
    A       = np.zeros((N,N), dtype=np.float32)
    for i,ns in enumerate(neigh):
        for j in ns[1:]: A[i,j]=A[j,i]=1.
    deg     = A.sum(axis=1, keepdims=True).clip(min=1.)
    A_norm  = A / deg

    max_deg = max((A[i]>0).sum()+1 for i in range(N))
    ni_np   = np.full((N,max_deg),-1,dtype=np.int64)
    for i in range(N):
        nb = [i]+[j for j in np.where(A[i]>0)[0].tolist()]
        ni_np[i,:len(nb)] = nb

    return X_dyn_np, X_static_np, y_np, grid_ids, A_norm, ni_np

def panel_grid_masks(grid_ids, train_grids, val_grids, test_grids, M):
    gmap  = {g:i for i,g in enumerate(grid_ids)}
    tr_idx = torch.tensor([gmap[g] for g in train_grids if g in gmap], dtype=torch.long)
    va_idx = torch.tensor([gmap[g] for g in val_grids   if g in gmap], dtype=torch.long)
    te_idx = torch.tensor([gmap[g] for g in test_grids  if g in gmap], dtype=torch.long)
    return tr_idx, va_idx, te_idx

def panel_train_eval(model_fn, X_dyn, X_static, y, ni, tr_idx, va_idx, te_idx,
                     criterion, lr, wd, tag, forward_kwargs=None):
    model = model_fn().to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=lr*0.01)
    fkw   = forward_kwargs or {}

    best_score, best_state, best_th, no_improve = -1., None, 0.5, 0

    for ep in range(1, MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits = model(X_dyn, X_static, **fkw)
        y_tr   = y[:, tr_idx].reshape(-1)
        l_tr   = logits[:, tr_idx, :].reshape(-1,2)
        mask   = y_tr >= 0
        criterion(l_tr[mask], y_tr[mask]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            logits_all = model(X_dyn, X_static, **fkw)
            prob_all   = torch.softmax(logits_all,-1)[...,1]
            p_va = prob_all[:,va_idx].reshape(-1).cpu().numpy()
            y_va = y[:,va_idx].reshape(-1).cpu().numpy()
            mva  = y_va >= 0
            val_th, score = tune_threshold(p_va[mva], y_va[mva])

        if score > best_score:
            best_score, best_th, no_improve = score, val_th, 0
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else:
            no_improve += 1
        if ep==1 or ep%50==0:
            print(f'  [{tag}] Ep {ep:03d} | val_f1={score:.4f} (th={val_th:.3f}) | ni={no_improve}/{PATIENCE}')
        if no_improve >= PATIENCE:
            print(f'  Early stop @ {ep}. Best val_f1={best_score:.4f}'); break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        logits_all = model(X_dyn, X_static, **fkw)
        prob_all   = torch.softmax(logits_all,-1)[...,1]
        p_te = prob_all[:,te_idx].reshape(-1).cpu().numpy()
        y_te = y[:,te_idx].reshape(-1).cpu().numpy()
        mte  = y_te >= 0
    pred = (p_te[mte] >= best_th).astype(int)
    m    = calc_metrics(y_te[mte], pred)
    print(f'\n  [{tag}] Test → F1_macro={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  Bal={m["balanced_acc"]:.4f}')
    print(f'  Confusion:\n  {confusion_matrix(y_te[mte], pred, labels=[0,1])}')
    return m

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — DualRNN (inductive)
# ═══════════════════════════════════════════════════════════════════════════════
class DualRNN(nn.Module):
    def __init__(self, hidden_size, num_layers, bidirectional, dropout, static_dim, mlp_hidden, rnn_type='lstm'):
        super().__init__()
        RNN = nn.LSTM if rnn_type=='lstm' else nn.GRU
        rod  = hidden_size*(2 if bidirectional else 1)
        kw   = dict(num_layers=num_layers,batch_first=True,bidirectional=bidirectional,
                    dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc = RNN(1,hidden_size,**kw); self.rnn_dm = RNN(1,hidden_size,**kw)
        self.mlp = nn.Sequential(nn.LayerNorm(rod*2+static_dim),
                                  nn.Linear(rod*2+static_dim,mlp_hidden),nn.GELU(),nn.Dropout(dropout),
                                  nn.Linear(mlp_hidden,2))
    def forward(self, tc, dm, st):
        return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:],self.rnn_dm(dm)[0][:,-1,:],st],1))

class DualDataset(Dataset):
    def __init__(self, df, static_cols, scaler):
        self.tc = torch.tensor(np.stack([to_fixed(x,T_EFF) for x in df[SEQ_TC]]).reshape(-1,T_EFF,1))
        self.dm = torch.tensor(np.stack([to_fixed(x,T_EFF) for x in df[SEQ_DM]]).reshape(-1,T_EFF,1))
        raw = df[static_cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
        self.st = torch.tensor(scaler.transform(raw))
        self.y  = torch.tensor(df[BIN_COL].astype(int).values)
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.tc[i],self.dm[i],self.st[i],self.y[i]

def train_dual_rnn(df, tr_grids, va_grids, te_grids, static_cols):
    df_tr = df[df[GRID_COL].isin(tr_grids)].reset_index(drop=True)
    df_va = df[df[GRID_COL].isin(va_grids)].reset_index(drop=True)
    df_te = df[df[GRID_COL].isin(te_grids)].reset_index(drop=True)
    scaler = StandardScaler().fit(df_tr[static_cols].apply(pd.to_numeric,errors='coerce')
                                  .replace([np.inf,-np.inf],np.nan).fillna(0.).values)
    p = DUAL_P
    model = DualRNN(p['hidden_size'],p['num_layers'],p['bidirectional'],p['dropout'],
                    len(static_cols),p['mlp_hidden'],p['rnn_type']).to(DEVICE)
    cw    = class_weights(df_tr[BIN_COL].values)
    crit  = FocalLoss(weight=cw, gamma=p['focal_gamma'])   # use DUAL_P's focal_gamma
    opt   = torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=MAX_EPOCHS,eta_min=p['lr']*0.01)

    ld_tr = DataLoader(DualDataset(df_tr,static_cols,scaler),batch_size=p['batch_size'],shuffle=True)
    ld_va = DataLoader(DualDataset(df_va,static_cols,scaler),batch_size=512,shuffle=False)
    ld_te = DataLoader(DualDataset(df_te,static_cols,scaler),batch_size=512,shuffle=False)

    best_score,best_state,best_th,ni = -1.,None,0.5,0
    for ep in range(1,MAX_EPOCHS+1):
        model.train()
        for tc,dm,st,y in ld_tr:
            opt.zero_grad()
            crit(model(tc.to(DEVICE),dm.to(DEVICE),st.to(DEVICE)),y.to(DEVICE)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv,yv=[],[]
            for tc,dm,st,y in ld_va:
                pv.append(torch.softmax(model(tc.to(DEVICE),dm.to(DEVICE),st.to(DEVICE)),-1)[:,1].cpu())
                yv.append(y)
            pv=torch.cat(pv).numpy(); yv=torch.cat(yv).numpy()
            val_th,score = tune_threshold(pv,yv)
        if score>best_score: best_score,best_th,ni,best_state=score,val_th,0,{k:v.cpu().clone() for k,v in model.state_dict().items()}
        else: ni+=1
        if ep==1 or ep%50==0: print(f'  [DualRNN] Ep {ep:03d} | val_f1={score:.4f} | ni={ni}/{PATIENCE}')
        if ni>=PATIENCE: print(f'  Early stop @{ep}. Best={best_score:.4f}'); break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pt,yt=[],[]
        for tc,dm,st,y in ld_te:
            pt.append(torch.softmax(model(tc.to(DEVICE),dm.to(DEVICE),st.to(DEVICE)),-1)[:,1].cpu())
            yt.append(y)
        pt=torch.cat(pt).numpy(); yt=torch.cat(yt).numpy()
    pred=(pt>=best_th).astype(int)
    m=calc_metrics(yt,pred)
    print(f'\n  [DualRNN] Test → F1={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  Bal={m["balanced_acc"]:.4f}')
    print(f'  Confusion:\n  {confusion_matrix(yt,pred,labels=[0,1])}')
    return m

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — AGG-DGRU (transductive panel)
# ═══════════════════════════════════════════════════════════════════════════════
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
        kw=dict(num_layers=num_layers,batch_first=True,bidirectional=bidirectional,dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1,hidden_size,**kw); self.rnn_dm=RNN(1,hidden_size,**kw)
        self.pool_tc=TemporalAttnPool(rod); self.pool_dm=TemporalAttnPool(rod)
        self.static_enc=nn.Sequential(nn.LayerNorm(static_dim),nn.Linear(static_dim,rod),nn.GELU(),nn.Dropout(dropout))
        self.cross_gate=nn.Sequential(nn.Linear(rod*3,rod),nn.Sigmoid())
        self.fusion=nn.Sequential(nn.LayerNorm(rod*2),nn.Linear(rod*2,d_model),nn.GELU(),nn.Dropout(dropout))
        self.spatial_blocks=nn.ModuleList([SpatBlock(d_model,nhead,dim_feedforward,dropout) for _ in range(num_spatial_layers)])
        self.classifier=nn.Sequential(nn.LayerNorm(d_model),nn.Linear(d_model,d_model),nn.GELU(),nn.Dropout(dropout),nn.Linear(d_model,2))
    def forward(self,x_dyn,x_static,ni):
        B,N,T,_=x_dyn.shape; tc=x_dyn[...,0:1].reshape(B*N,T,1); dm=x_dyn[...,1:2].reshape(B*N,T,1); st=x_static.reshape(B*N,-1)
        emb_tc,_=self.pool_tc(self.rnn_tc(tc)[0]); emb_dm,_=self.pool_dm(self.rnn_dm(dm)[0]); emb_st=self.static_enc(st)
        g=self.cross_gate(torch.cat([emb_tc,emb_dm,emb_st],-1)); comb=g*emb_tc+(1-g)*emb_dm
        h=self.fusion(torch.cat([comb,emb_st],-1)).reshape(B,N,-1)
        for blk in self.spatial_blocks: h=blk(h,ni)
        return self.classifier(h)

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 3 — STGCN (transductive panel, dense adj)
# ═══════════════════════════════════════════════════════════════════════════════
class GraphConv(nn.Module):
    def __init__(self,ic,oc): super().__init__(); self.l=nn.Linear(ic,oc)
    def forward(self,x,A): return self.l(torch.einsum('ij,bjtc->bitc',A,x))

class TemporalConv(nn.Module):
    def __init__(self,ic,oc,k=3):
        super().__init__(); self.c=nn.Conv2d(ic,oc,(1,k),padding=(0,k//2))
    def forward(self,x): return self.c(x.permute(0,3,1,2)).permute(0,2,3,1)

class STGCNBlock(nn.Module):
    def __init__(self,ic,hc,drop=0.3):
        super().__init__()
        self.t1=TemporalConv(ic,hc); self.g=GraphConv(hc,hc); self.t2=TemporalConv(hc,hc)
        self.norm=nn.LayerNorm(hc); self.dr=nn.Dropout(drop)
        self.res=nn.Linear(ic,hc) if ic!=hc else nn.Identity()
    def forward(self,x,A):
        r=self.res(x); x=F.relu(self.t1(x)); x=F.relu(self.g(x,A)); x=self.t2(x)
        return self.dr(F.relu(self.norm(x+r)))

class STGCNClassifier(nn.Module):
    def __init__(self,dynamic_channels,static_dim,hidden_channels=64,static_hidden=32,num_blocks=2,dropout=0.3):
        super().__init__()
        blocks=[]; ic=dynamic_channels
        for _ in range(num_blocks): blocks.append(STGCNBlock(ic,hidden_channels,dropout)); ic=hidden_channels
        self.blocks=nn.ModuleList(blocks)
        self.static_mlp=nn.Sequential(nn.Linear(static_dim,static_hidden),nn.ReLU(),nn.Dropout(dropout))
        self.clf=nn.Sequential(nn.Linear(hidden_channels+static_hidden,hidden_channels),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden_channels,2))
    def forward(self,x_dyn,x_static,A_norm):
        x=x_dyn
        for blk in self.blocks: x=blk(x,A_norm)
        return self.clf(torch.cat([x.mean(2),self.static_mlp(x_static)],-1))

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 4 — GAT (transductive row-graph, PyG)
# ═══════════════════════════════════════════════════════════════════════════════
class GATClassifier(nn.Module):
    def __init__(self,in_channels,hidden_channels=64,heads=4,num_layers=2,dropout=0.3):
        super().__init__(); self.drop=dropout; self.convs=nn.ModuleList()
        self.convs.append(GATConv(in_channels,hidden_channels,heads=heads,concat=True,dropout=dropout,add_self_loops=True))
        for _ in range(num_layers-2):
            self.convs.append(GATConv(hidden_channels*heads,hidden_channels,heads=heads,concat=True,dropout=dropout,add_self_loops=True))
        self.out=GATConv(hidden_channels*heads,2,heads=1,concat=False,dropout=dropout,add_self_loops=True)
    def forward(self,x,edge_index):
        for c in self.convs: x=F.dropout(x,p=self.drop,training=self.training); x=F.elu(c(x,edge_index))
        return self.out(F.dropout(x,p=self.drop,training=self.training),edge_index)

def build_gat_features(df, static_cols, scaler, T):
    static = df[static_cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
    static = scaler.transform(static)
    tc = np.stack([to_fixed(x,T) for x in df[SEQ_TC]])
    dm = np.stack([to_fixed(x,T) for x in df[SEQ_DM]])
    tc_stats = np.stack([tc.mean(1),tc.std(1),tc.max(1),tc.sum(1)],1)
    dm_stats = np.stack([dm.mean(1),dm.std(1),dm.max(1),dm.sum(1)],1)
    return np.concatenate([static,tc,dm,tc_stats,dm_stats],1).astype(np.float32)

def build_gat_edges(df):
    lon_col = resolve_lon(df); edge_set = set()
    for _, part in df.groupby(MONTH_COL, sort=False):
        coords = part[[LAT_COL,lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
        ids    = part.index.to_numpy(); k=min(K_NBRS+1,len(part))
        _,nbrs = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(coords)
        for li,ns in enumerate(nbrs):
            u=int(ids[li])
            for lj in ns[1:]:
                v=int(ids[lj])
                edge_set.add((u,v)); edge_set.add((v,u))
    df_s = df.sort_values([GRID_COL,MONTH_COL])
    for _, part in df_s.groupby(GRID_COL, sort=False):
        ids = part.index.tolist()
        for u,v in zip(ids[:-1],ids[1:]):
            edge_set.add((int(u),int(v))); edge_set.add((int(v),int(u)))
    return torch.tensor(sorted(edge_set),dtype=torch.long).t().contiguous()

def filter_edges(edge_index, mask):
    keep = mask[edge_index[0]] & mask[edge_index[1]]
    return edge_index[:,keep]

def train_gat(df, tr_grids, va_grids, te_grids, static_cols):
    tr_mask_np = df[GRID_COL].isin(tr_grids).values
    va_mask_np = df[GRID_COL].isin(va_grids).values
    te_mask_np = df[GRID_COL].isin(te_grids).values

    scaler = StandardScaler().fit(
        df.loc[tr_mask_np, static_cols].apply(pd.to_numeric,errors='coerce')
        .replace([np.inf,-np.inf],np.nan).fillna(0.).values)

    x_raw   = build_gat_features(df, static_cols, scaler, T_GAT)
    x_all   = torch.tensor(x_raw, dtype=torch.float32, device=DEVICE)
    y_all   = torch.tensor(df[BIN_COL].values, dtype=torch.long, device=DEVICE)
    ei_all  = build_gat_edges(df).to(DEVICE)

    tr_mask = torch.tensor(tr_mask_np, device=DEVICE)
    va_mask = torch.tensor(va_mask_np, device=DEVICE)
    te_mask = torch.tensor(te_mask_np, device=DEVICE)
    ei_tr   = filter_edges(ei_all, tr_mask)
    ei_va   = filter_edges(ei_all, tr_mask | va_mask)

    p = GAT_P
    model = GATClassifier(x_all.shape[1], p['hidden_channels'], p['heads'],
                           p['num_layers'], p['dropout']).to(DEVICE)
    cw    = class_weights(df.loc[tr_mask_np, BIN_COL].values)
    crit  = FocalLoss(weight=cw, gamma=p['focal_gamma'])   # use GAT_P's focal_gamma
    opt   = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=p['lr']*0.01)

    best_score, best_state, best_th, ni = -1., None, 0.5, 0
    for ep in range(1, MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits = model(x_all, ei_tr)
        crit(logits[tr_mask], y_all[tr_mask]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            logits_va  = model(x_all, ei_va)
            p_va       = torch.softmax(logits_va,-1)[va_mask,1].cpu().numpy()
            y_va       = y_all[va_mask].cpu().numpy()
            val_th, score = tune_threshold(p_va, y_va)

        if score > best_score:
            best_score, best_th, ni = score, val_th, 0
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else: ni+=1
        if ep==1 or ep%50==0:
            print(f'  [GAT] Ep {ep:03d} | val_f1={score:.4f} (th={val_th:.3f}) | ni={ni}/{PATIENCE}')
        if ni>=PATIENCE: print(f'  Early stop @{ep}. Best={best_score:.4f}'); break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        logits_te = model(x_all, ei_all)
        p_te = torch.softmax(logits_te,-1)[te_mask,1].cpu().numpy()
        y_te = y_all[te_mask].cpu().numpy()
    pred = (p_te >= best_th).astype(int)
    m = calc_metrics(y_te, pred)
    print(f'\n  [GAT] Test → F1={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  Bal={m["balanced_acc"]:.4f}')
    print(f'  Confusion:\n  {confusion_matrix(y_te,pred,labels=[0,1])}')
    return m

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
print('\n'+'='*70)
print('Grid-Split Unified Evaluation v3 — DualRNN(Optuna) / AGG-DGRU(Optuna) / STGCN(manual) / GAT(Optuna)')
print('='*70)

df = load_df()
static_cols = get_static_cols(df)
print(f'Loaded {len(df)} rows  |  static cols: {len(static_cols)}')
tr_grids, va_grids, te_grids = make_grid_split(df)

tr_rows = df[df[GRID_COL].isin(tr_grids)]
static_scaler = StandardScaler().fit(
    tr_rows[static_cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values)

results = {}

# ── DualRNN ──────────────────────────────────────────────────────────────────
print('\n'+'-'*60)
print('Training DualRNN (inductive, Optuna params) ...')
set_seed()
results['DualRNN'] = train_dual_rnn(df, tr_grids, va_grids, te_grids, static_cols)

# ── AGG-DGRU ──────────────────────────────────────────────────────────────────
print('\n'+'-'*60)
print('Training AGG-DGRU (transductive, Optuna params) ...')
set_seed()
tc_sc_agg = StandardScaler().fit(
    np.stack([to_fixed(x,T_EFF) for x in tr_rows[SEQ_TC]]).reshape(-1,1))
dm_sc_agg = StandardScaler().fit(
    np.stack([to_fixed(x,T_EFF) for x in tr_rows[SEQ_DM]]).reshape(-1,1))
Xd,Xs,Y,gids,A_norm,ni_np = build_panel(df,static_cols,static_scaler,tc_sc_agg,dm_sc_agg,T_EFF)
Xd_t=torch.tensor(Xd,device=DEVICE); Xs_t=torch.tensor(Xs,device=DEVICE)
Y_t=torch.tensor(Y,device=DEVICE);   ni_t=torch.tensor(ni_np,device=DEVICE)
tr_idx,va_idx,te_idx = panel_grid_masks(gids,tr_grids,va_grids,te_grids,len(df[MONTH_COL].unique()))
y_tr_flat = Y_t[:,tr_idx].reshape(-1).cpu().numpy(); y_tr_flat = y_tr_flat[y_tr_flat>=0]
crit_agg = FocalLoss(weight=class_weights(y_tr_flat), gamma=AGG_P['focal_gamma'])
p=AGG_P
results['AGG-DGRU'] = panel_train_eval(
    lambda: AGGDGRU(Xs_t.shape[-1],p['rnn_type'],p['hidden_size'],p['num_layers'],
                    p['bidirectional'],p['d_model'],p['nhead'],p['num_spatial_layers'],
                    p['dim_feedforward'],p['dropout']),
    Xd_t, Xs_t, Y_t, ni_t, tr_idx, va_idx, te_idx,
    crit_agg, p['lr'], p['weight_decay'], 'AGG-DGRU',
    forward_kwargs={'ni': ni_t})

# ── STGCN ─────────────────────────────────────────────────────────────────────
print('\n'+'-'*60)
print('Training STGCN (transductive, manual params — no Optuna run) ...')
set_seed()
tc_sc_st = StandardScaler().fit(
    np.stack([to_fixed(x,T_STGCN) for x in tr_rows[SEQ_TC]]).reshape(-1,1))
dm_sc_st = StandardScaler().fit(
    np.stack([to_fixed(x,T_STGCN) for x in tr_rows[SEQ_DM]]).reshape(-1,1))
Xd_s,Xs_s,Y_s,gids_s,A_norm_s,_ = build_panel(df,static_cols,static_scaler,tc_sc_st,dm_sc_st,T_STGCN)
Xd_st=torch.tensor(Xd_s,device=DEVICE); Xs_st=torch.tensor(Xs_s,device=DEVICE)
Y_st=torch.tensor(Y_s,device=DEVICE);   A_st=torch.tensor(A_norm_s,device=DEVICE)
tr_idx_s,va_idx_s,te_idx_s = panel_grid_masks(gids_s,tr_grids,va_grids,te_grids,len(df[MONTH_COL].unique()))
y_tr_s = Y_st[:,tr_idx_s].reshape(-1).cpu().numpy(); y_tr_s=y_tr_s[y_tr_s>=0]
crit_st = FocalLoss(weight=class_weights(y_tr_s), gamma=STGCN_P['focal_gamma'])
ps=STGCN_P
results['STGCN'] = panel_train_eval(
    lambda: STGCNClassifier(2,Xs_st.shape[-1],ps['hidden_channels'],ps['static_hidden'],
                             ps['num_blocks'],ps['dropout']),
    Xd_st, Xs_st, Y_st, None, tr_idx_s, va_idx_s, te_idx_s,
    crit_st, ps['lr'], ps['weight_decay'], 'STGCN',
    forward_kwargs={'A_norm': A_st})

# ── GAT ───────────────────────────────────────────────────────────────────────
print('\n'+'-'*60)
print('Training GAT (transductive row-graph, Optuna params) ...')
set_seed()
results['GAT'] = train_gat(df, tr_grids, va_grids, te_grids, static_cols)

# ── RESULTS TABLE ─────────────────────────────────────────────────────────────
print('\n'+'='*95)
print('GRID-SPLIT EVALUATION RESULTS v3  (DualRNN/GAT: Optuna params | STGCN: manual)')
print('(test: 18 c0 + ~367 c1 grids — never seen during training)')
print('='*95)
print(f"{'Model':<12} {'F1_macro':>9} {'F1_c0':>7} {'F1_c1':>7} {'Prec_c0':>9} {'Rec_c0':>8} {'Bal_Acc':>9}")
print('-'*95)
for name,m in results.items():
    print(f"{name:<12} {m['f1_macro']:>9.4f} {m['f1_0']:>7.4f} {m['f1_1']:>7.4f} "
          f"{m['prec_0']:>9.4f} {m['rec_0']:>8.4f} {m['balanced_acc']:>9.4f}")
print('='*95)

out_csv = Path(SAVE_DIR)/'grid_split_v3.csv'
pd.DataFrame([{'model':k,**v} for k,v in results.items()]).to_csv(out_csv,index=False)
print(f'\nSaved: {out_csv}')

# ── PLOT ──────────────────────────────────────────────────────────────────────
fig,axes=plt.subplots(1,3,figsize=(14,5))
fig.suptitle('Grid-Split Evaluation v3 — Optuna params (DualRNN/GAT/AGG-DGRU) | STGCN manual',fontsize=10,fontweight='bold')
colors=['#3498db','#e74c3c','#2ecc71','#f39c12']
for ax,(col,lbl) in zip(axes,[('f1_macro','F1 Macro'),('f1_0','F1 Class-0'),('balanced_acc','Balanced Acc')]):
    vals=[results[m][col] for m in results]; names=list(results.keys())
    bars=ax.bar(names,vals,color=colors,edgecolor='white',width=0.55)
    ax.set_ylim(0,1.1); ax.set_title(lbl,fontweight='bold')
    for bar,v in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2,v+0.02,f'{v:.3f}',ha='center',fontsize=9,fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='y',alpha=0.3,ls='--')
plt.tight_layout()
fig.savefig(Path(SAVE_DIR)/'grid_split_v3.png',dpi=150,bbox_inches='tight')
plt.close(); print('Plot saved.\nDone.')
