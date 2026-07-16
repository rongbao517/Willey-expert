# -*- coding: utf-8 -*-
"""
Oracle ceiling experiment — NO grid split.
ALL 1924 grids participate in training.  Evaluation is in-sample (same data).

Purpose: establish the theoretical upper bound for F1_c0 on this dataset.
  - If F1_c0 >> grid-split result → model CAN learn the pattern; generalization
    is the bottleneck; training optimisation alone won't bridge the gap.
  - If F1_c0 ≈ grid-split result → features lack discriminative power; no
    training trick will help much.

Models:
  FeatSim-Oracle : AGG-DGRU-FeatSim, all grids as training pool
  DualRNN-Oracle : DualRNN (simple inductive baseline), all grids as training
  RF-Oracle      : RandomForest, all grids, for reference
"""

import os, ast, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, balanced_accuracy_score, confusion_matrix,
)

warnings.filterwarnings('ignore')

CSV_PATH   = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR   = '/home/b5by/zhirong.b5by/work/willey revise/grid_split_results'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED       = 42
MAX_EPOCHS = 600
PATIENCE   = 80
WARMUP_EP  = 20
TOP_K_SIM  = 16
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
             weight_decay=3.670129882717633e-05, focal_gamma=3.0)

DUAL_P = dict(rnn_type='lstm', hidden_size=64, num_layers=2, bidirectional=True,
              mlp_hidden=128, dropout=0.2, lr=5e-4, weight_decay=1e-4, batch_size=256)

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

def tune_threshold_c0(prob_pos, y_true):
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.02, 0.98, 241):
        sc = f1_score(y_true, (prob_pos>=th).astype(int), pos_label=0, zero_division=0)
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

# ── panel builder (ALL grids = training) ──────────────────────────────────────
def build_panel_all(df, static_cols, T):
    lon_col   = resolve_lon(df)
    grid_info = (df[[GRID_COL,LAT_COL,lon_col]]
                 .drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True))
    grid_ids  = grid_info[GRID_COL].tolist()
    gmap      = {g:i for i,g in enumerate(grid_ids)}
    months    = sorted(df[MONTH_COL].unique())
    mmap      = {m:i for i,m in enumerate(months)}
    M, N, D   = len(months), len(grid_ids), len(static_cols)

    static_raw = (df[static_cols].apply(pd.to_numeric, errors='coerce')
                  .replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32))
    scaler = StandardScaler().fit(static_raw)
    static_sc = scaler.transform(static_raw)

    tc_raw = np.stack([to_fixed(x,T) for x in df[SEQ_TC]])
    dm_raw = np.stack([to_fixed(x,T) for x in df[SEQ_DM]])
    tc_sc_obj = StandardScaler().fit(tc_raw.reshape(-1,1))
    dm_sc_obj = StandardScaler().fit(dm_raw.reshape(-1,1))
    tc_sc = tc_sc_obj.transform(tc_raw.reshape(-1,1)).reshape(tc_raw.shape).astype(np.float32)
    dm_sc = dm_sc_obj.transform(dm_raw.reshape(-1,1)).reshape(dm_raw.shape).astype(np.float32)

    X_dyn_np    = np.zeros((M,N,T,2),  dtype=np.float32)
    X_static_np = np.zeros((M,N,D),    dtype=np.float32)
    y_np        = np.full( (M,N), -1,  dtype=np.int64)

    for row_i, row in df.iterrows():
        m,n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
        X_dyn_np[m,n,:,0]  = tc_sc[row_i]
        X_dyn_np[m,n,:,1]  = dm_sc[row_i]
        X_static_np[m,n]   = static_sc[row_i]
        y_np[m,n]           = int(row[BIN_COL])

    all_idx = torch.arange(N, dtype=torch.long)
    return X_dyn_np, X_static_np, y_np, grid_ids, all_idx, scaler, tc_sc_obj, dm_sc_obj

# ═══════════════════════════════════════════════════════════════════════════════
# FeatSim model (same as v2)
# ═══════════════════════════════════════════════════════════════════════════════
class TemporalAttnPool(nn.Module):
    def __init__(self,d):
        super().__init__(); self.s=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(self,x): w=torch.softmax(self.s(x).squeeze(-1),1); return (x*w.unsqueeze(-1)).sum(1),w

class TemporalEncoder(nn.Module):
    def __init__(self, static_dim, p):
        super().__init__()
        RNN = nn.LSTM if p['rnn_type']=='lstm' else nn.GRU
        rod  = p['hidden_size']*(2 if p['bidirectional'] else 1)
        kw   = dict(num_layers=p['num_layers'], batch_first=True,
                    bidirectional=p['bidirectional'],
                    dropout=p['dropout'] if p['num_layers']>1 else 0.)
        self.rnn_tc = RNN(1, p['hidden_size'], **kw)
        self.rnn_dm = RNN(1, p['hidden_size'], **kw)
        self.pool_tc = TemporalAttnPool(rod); self.pool_dm = TemporalAttnPool(rod)
        self.static_enc = nn.Sequential(nn.LayerNorm(static_dim),
                                         nn.Linear(static_dim, rod), nn.GELU(),
                                         nn.Dropout(p['dropout']))
        self.cross_gate = nn.Sequential(nn.Linear(rod*3, rod), nn.Sigmoid())
        self.fusion = nn.Sequential(nn.LayerNorm(rod*2), nn.Linear(rod*2, p['d_model']),
                                    nn.GELU(), nn.Dropout(p['dropout']))
    def forward(self, x_dyn, x_static):
        B,N,T,_ = x_dyn.shape
        tc = x_dyn[...,0:1].reshape(B*N,T,1); dm = x_dyn[...,1:2].reshape(B*N,T,1)
        st = x_static.reshape(B*N,-1)
        emb_tc,_ = self.pool_tc(self.rnn_tc(tc)[0])
        emb_dm,_ = self.pool_dm(self.rnn_dm(dm)[0])
        emb_st   = self.static_enc(st)
        g = self.cross_gate(torch.cat([emb_tc,emb_dm,emb_st],-1))
        return self.fusion(torch.cat([g*emb_tc+(1-g)*emb_dm, emb_st],-1)).reshape(B,N,-1)

class FeatSimBlock(nn.Module):
    def __init__(self, d, n_heads, top_k, ff, drop):
        super().__init__()
        self.n_heads=n_heads; self.hd=d//n_heads; self.scale=self.hd**-0.5; self.top_k=top_k
        self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False)
        self.v=nn.Linear(d,d,bias=False); self.o=nn.Linear(d,d)
        self.gate=nn.Sequential(nn.Linear(d*2,d),nn.Sigmoid())
        self.drop=nn.Dropout(drop); self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.ffn=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(drop),nn.Linear(ff,d))
    def forward(self, h, tr_idx):
        B,N,d=h.shape; H,HD=self.n_heads,self.hd
        h_tr=h[:,tr_idx,:]; N_tr=h_tr.shape[1]
        q=self.q(self.n1(h   )).view(B,N,   H,HD).transpose(1,2)
        k=self.k(self.n1(h_tr)).view(B,N_tr,H,HD).transpose(1,2)
        v=self.v(     h_tr    ).view(B,N_tr,H,HD).transpose(1,2)
        sim=torch.matmul(q,k.transpose(-1,-2))*self.scale
        K=min(self.top_k,N_tr)
        sim=sim.masked_fill(sim<sim.topk(K,dim=-1).values[...,-1:],-1e9)
        attn=self.drop(torch.softmax(sim,dim=-1))
        ctx=self.o(torch.matmul(attn,v).transpose(1,2).reshape(B,N,d))
        g=self.gate(torch.cat([h,ctx],-1))
        h=h+self.drop(g*ctx)
        return h+self.drop(self.ffn(self.n2(h)))

class AGGDGRU_FeatSim(nn.Module):
    def __init__(self, static_dim, p, top_k):
        super().__init__()
        self.enc = TemporalEncoder(static_dim, p)
        self.spa = nn.ModuleList([FeatSimBlock(p['d_model'], p['nhead'], top_k,
                                               p['dim_feedforward'], p['dropout'])
                                  for _ in range(p['num_spatial_layers'])])
        d=p['d_model']
        self.clf=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),
                                nn.Dropout(p['dropout']),nn.Linear(d,2))
    def forward(self, x_dyn, x_static, tr_idx):
        h=self.enc(x_dyn,x_static)
        for blk in self.spa: h=blk(h,tr_idx)
        return self.clf(h)

# ═══════════════════════════════════════════════════════════════════════════════
# DualRNN model
# ═══════════════════════════════════════════════════════════════════════════════
class DualRNN(nn.Module):
    def __init__(self, hidden_size, num_layers, bidirectional, dropout, static_dim, mlp_hidden, rnn_type='lstm'):
        super().__init__()
        RNN=nn.LSTM if rnn_type=='lstm' else nn.GRU
        rod=hidden_size*(2 if bidirectional else 1)
        kw=dict(num_layers=num_layers,batch_first=True,bidirectional=bidirectional,
                dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1,hidden_size,**kw); self.rnn_dm=RNN(1,hidden_size,**kw)
        self.mlp=nn.Sequential(nn.LayerNorm(rod*2+static_dim),
                                nn.Linear(rod*2+static_dim,mlp_hidden),nn.GELU(),
                                nn.Dropout(dropout),nn.Linear(mlp_hidden,2))
    def forward(self,tc,dm,st):
        return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:],
                                    self.rnn_dm(dm)[0][:,-1,:],st],1))

class DualDataset(Dataset):
    def __init__(self, df, static_cols, scaler):
        raw=df[static_cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
        self.tc=torch.tensor(np.stack([to_fixed(x,T_EFF) for x in df[SEQ_TC]]).reshape(-1,T_EFF,1))
        self.dm=torch.tensor(np.stack([to_fixed(x,T_EFF) for x in df[SEQ_DM]]).reshape(-1,T_EFF,1))
        self.st=torch.tensor(scaler.transform(raw))
        self.y =torch.tensor(df[BIN_COL].astype(int).values)
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.tc[i],self.dm[i],self.st[i],self.y[i]

# ── training helpers ──────────────────────────────────────────────────────────
def make_lr_scheduler(opt, lr):
    warmup = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=0.01, end_factor=1.0, total_iters=WARMUP_EP)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=MAX_EPOCHS-WARMUP_EP, eta_min=lr*0.01)
    return torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warmup, cosine], milestones=[WARMUP_EP])

def print_result(tag, m, cm):
    print(f'\n  [{tag}] F1_macro={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  '
          f'Prec_c0={m["prec_0"]:.4f}  Rec_c0={m["rec_0"]:.4f}  Bal={m["balanced_acc"]:.4f}')
    print(f'  Confusion:\n  {cm}')
    c0_found = cm[0,0]; c0_total = cm[0].sum()
    print(f'  c0 identified: {c0_found}/{c0_total} ({100*c0_found/max(c0_total,1):.1f}%)')

# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1 — RF Oracle (quick, no GPU)
# ═══════════════════════════════════════════════════════════════════════════════
print('\n'+'='*70)
print('ORACLE CEILING — ALL 1924 grids used for training')
print('Evaluation: in-sample (same data the model was trained on)')
print('='*70)

df = load_df()
static_cols = get_static_cols(df)
print(f'Loaded {len(df)} rows  |  class-0: {(df[BIN_COL]==0).sum()}  class-1: {(df[BIN_COL]==1).sum()}')
print(f'static cols: {len(static_cols)}')

# ── RF Oracle ─────────────────────────────────────────────────────────────────
print('\n--- RF Oracle (in-sample) ---')
# grid-level features (same as run_rf_baseline.py)
le = LabelEncoder()
df['_AT'] = le.fit_transform(df['Area Type'].astype(str))
static_cols_rf = ['Latitude','Longtitude','_AT','Dist_km','Avg_House_Price']
tc_stats = np.stack([to_fixed(v,T_EFF) for v in df[SEQ_TC]])
dm_stats = np.stack([to_fixed(v,T_EFF) for v in df[SEQ_DM]])
tc_s = np.stack([tc_stats.mean(1),tc_stats.std(1),tc_stats.max(1),tc_stats.min(1)],1)
dm_s = np.stack([dm_stats.mean(1),dm_stats.std(1),dm_stats.max(1),dm_stats.min(1)],1)
df_feat = df[['Grid ID', BIN_COL]].copy()
for i,c in enumerate(static_cols_rf): df_feat[c] = df[c].apply(pd.to_numeric,errors='coerce').fillna(0.).values
for i,n in enumerate(['tc_mean','tc_std','tc_max','tc_min']): df_feat[n]=tc_s[:,i]
for i,n in enumerate(['dm_mean','dm_std','dm_max','dm_min']): df_feat[n]=dm_s[:,i]
grid_df = df_feat.groupby('Grid ID').agg(label=(BIN_COL,'first'),
    **{c:(c,'mean') for c in static_cols_rf+['tc_mean','tc_std','tc_max','tc_min',
                                               'dm_mean','dm_std','dm_max','dm_min']}).reset_index()
X_rf = grid_df[static_cols_rf+['tc_mean','tc_std','tc_max','tc_min',
                                  'dm_mean','dm_std','dm_max','dm_min']].values
y_rf = grid_df['label'].values
rf = RandomForestClassifier(n_estimators=500, class_weight='balanced', random_state=SEED, n_jobs=-1)
rf.fit(X_rf, y_rf)
pred_rf = rf.predict(X_rf)
m_rf = calc_metrics(y_rf, pred_rf)
cm_rf = confusion_matrix(y_rf, pred_rf, labels=[0,1])
print_result('RF-Oracle', m_rf, cm_rf)

# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2 — DualRNN Oracle
# ═══════════════════════════════════════════════════════════════════════════════
print('\n--- DualRNN Oracle (in-sample) ---')
set_seed()
scaler_dual = StandardScaler().fit(
    df[static_cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values)
p = DUAL_P
model_dual = DualRNN(p['hidden_size'],p['num_layers'],p['bidirectional'],p['dropout'],
                     len(static_cols),p['mlp_hidden'],p['rnn_type']).to(DEVICE)
cw_dual = class_weights(df[BIN_COL].values)
crit_dual = FocalLoss(weight=cw_dual, gamma=AGG_P['focal_gamma'])
opt_dual  = torch.optim.AdamW(model_dual.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
sched_dual = make_lr_scheduler(opt_dual, p['lr'])

ds_all  = DualDataset(df, static_cols, scaler_dual)
ld_all  = DataLoader(ds_all, batch_size=p['batch_size'], shuffle=True)
ld_eval = DataLoader(ds_all, batch_size=1024, shuffle=False)

best_f1c0_d, best_state_d, best_th_d, ni_d = -1., None, 0.5, 0
for ep in range(1, MAX_EPOCHS+1):
    model_dual.train()
    for tc,dm,st,y in ld_all:
        opt_dual.zero_grad()
        crit_dual(model_dual(tc.to(DEVICE),dm.to(DEVICE),st.to(DEVICE)),y.to(DEVICE)).backward()
        torch.nn.utils.clip_grad_norm_(model_dual.parameters(),5.); opt_dual.step()
    sched_dual.step()
    model_dual.eval()
    with torch.no_grad():
        pv,yv=[],[]
        for tc,dm,st,y in ld_eval:
            pv.append(torch.softmax(model_dual(tc.to(DEVICE),dm.to(DEVICE),st.to(DEVICE)),-1)[:,1].cpu())
            yv.append(y)
        pv=torch.cat(pv).numpy(); yv=torch.cat(yv).numpy()
        val_th, score = tune_threshold_c0(pv, yv)
    if score > best_f1c0_d:
        best_f1c0_d,best_th_d,ni_d = score,val_th,0
        best_state_d={k:v.cpu().clone() for k,v in model_dual.state_dict().items()}
    else: ni_d+=1
    if ep<=WARMUP_EP or ep%100==0:
        print(f'  [DualRNN] Ep {ep:03d} | lr={opt_dual.param_groups[0]["lr"]:.2e} | '
              f'F1c0={score:.4f} | ni={ni_d}/{PATIENCE}')
    if ni_d>=PATIENCE: print(f'  Early stop @{ep}. Best F1c0={best_f1c0_d:.4f}'); break

model_dual.load_state_dict(best_state_d); model_dual.eval()
with torch.no_grad():
    pt,yt=[],[]
    for tc,dm,st,y in ld_eval:
        pt.append(torch.softmax(model_dual(tc.to(DEVICE),dm.to(DEVICE),st.to(DEVICE)),-1)[:,1].cpu())
        yt.append(y)
    pt=torch.cat(pt).numpy(); yt=torch.cat(yt).numpy()
pred_dual=(pt>=best_th_d).astype(int)
m_dual=calc_metrics(yt,pred_dual)
cm_dual=confusion_matrix(yt,pred_dual,labels=[0,1])
print_result('DualRNN-Oracle', m_dual, cm_dual)

# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3 — FeatSim Oracle
# ═══════════════════════════════════════════════════════════════════════════════
print('\n--- FeatSim Oracle (in-sample, all grids as training pool) ---')
set_seed()
Xd,Xs,Y,gids,all_idx,_,_,_ = build_panel_all(df, static_cols, T_EFF)
Xd_t=torch.tensor(Xd,device=DEVICE); Xs_t=torch.tensor(Xs,device=DEVICE)
Y_t =torch.tensor(Y, device=DEVICE);  all_idx_dev=all_idx.to(DEVICE)
N   = len(gids)

model_fs = AGGDGRU_FeatSim(Xs_t.shape[-1], AGG_P, top_k=TOP_K_SIM).to(DEVICE)
n_params = sum(p.numel() for p in model_fs.parameters() if p.requires_grad)
print(f'  Model params: {n_params:,}')

y_all_np = Y_t.reshape(-1).cpu().numpy(); y_all_np = y_all_np[y_all_np>=0]
crit_fs  = FocalLoss(weight=class_weights(y_all_np), gamma=AGG_P['focal_gamma'])
opt_fs   = torch.optim.AdamW(model_fs.parameters(), lr=AGG_P['lr'],
                               weight_decay=AGG_P['weight_decay'])
sched_fs = make_lr_scheduler(opt_fs, AGG_P['lr'])

best_f1c0_fs, best_state_fs, best_th_fs, ni_fs = -1., None, 0.5, 0
for ep in range(1, MAX_EPOCHS+1):
    model_fs.train(); opt_fs.zero_grad()
    logits = model_fs(Xd_t, Xs_t, all_idx_dev)
    y_flat = Y_t.reshape(-1); l_flat = logits.reshape(-1,2)
    mask   = y_flat >= 0
    crit_fs(l_flat[mask], y_flat[mask]).backward()
    torch.nn.utils.clip_grad_norm_(model_fs.parameters(), 5.)
    opt_fs.step(); sched_fs.step()

    model_fs.eval()
    with torch.no_grad():
        prob   = torch.softmax(model_fs(Xd_t, Xs_t, all_idx_dev), -1)[...,1]
        p_all  = prob.reshape(-1).cpu().numpy()
        y_eval = Y_t.reshape(-1).cpu().numpy()
        msk    = y_eval >= 0
        val_th, score = tune_threshold_c0(p_all[msk], y_eval[msk])

    if score > best_f1c0_fs:
        best_f1c0_fs,best_th_fs,ni_fs = score,val_th,0
        best_state_fs={k:v.cpu().clone() for k,v in model_fs.state_dict().items()}
    else: ni_fs+=1
    if ep<=WARMUP_EP or ep%100==0:
        print(f'  [FeatSim] Ep {ep:03d} | lr={opt_fs.param_groups[0]["lr"]:.2e} | '
              f'F1c0={score:.4f} | ni={ni_fs}/{PATIENCE}')
    if ni_fs>=PATIENCE: print(f'  Early stop @{ep}. Best F1c0={best_f1c0_fs:.4f}'); break

model_fs.load_state_dict(best_state_fs); model_fs.eval()
with torch.no_grad():
    prob  = torch.softmax(model_fs(Xd_t, Xs_t, all_idx_dev), -1)[...,1]
    p_all = prob.reshape(-1).cpu().numpy()
    y_all = Y_t.reshape(-1).cpu().numpy(); msk=y_all>=0
pred_fs=(p_all[msk]>=best_th_fs).astype(int)
m_fs=calc_metrics(y_all[msk],pred_fs)
cm_fs=confusion_matrix(y_all[msk],pred_fs,labels=[0,1])
print_result('FeatSim-Oracle', m_fs, cm_fs)

# ── final table ───────────────────────────────────────────────────────────────
print('\n'+'='*90)
print('ORACLE vs GRID-SPLIT — Feature Discriminability Check')
print('='*90)
print(f"{'Model':<28} {'Setting':<14} {'F1_macro':>9} {'F1_c0':>7} {'Rec_c0':>8} {'Bal_Acc':>9}")
print('-'*90)
grid_split_ref = [
    ('RF',            'grid-split', 0.4874, 0.0000, 0.0000, 0.4986),
    ('DualRNN',       'grid-split', 0.5403, 0.1215, 0.1111, 0.5372),
    ('AGG-FeatSim',   'grid-split', 0.5639, 0.1705, 0.1713, 0.5642),
]
for name,setting,fm,f0,r0,ba in grid_split_ref:
    print(f"  {name:<26} {setting:<14} {fm:>9.4f} {f0:>7.4f} {r0:>8.4f} {ba:>9.4f}")
print('-'*90)
for name,m in [('RF','oracle'),('DualRNN','oracle'),('FeatSim','oracle')]:
    mm = {'RF':m_rf,'DualRNN':m_dual,'FeatSim':m_fs}[name]
    print(f"  {name:<26} {'oracle (in-sample)':<14} {mm['f1_macro']:>9.4f} "
          f"{mm['f1_0']:>7.4f} {mm['rec_0']:>8.4f} {mm['balanced_acc']:>9.4f}")
print('='*90)

out = Path(SAVE_DIR)/'oracle_ceiling.csv'
pd.DataFrame([
    {'model':n,'setting':s,'f1_macro':fm,'f1_0':f0,'rec_0':r0,'balanced_acc':ba}
    for n,s,fm,f0,r0,ba in grid_split_ref
] + [
    {'model':'RF-Oracle',      'setting':'oracle', **m_rf},
    {'model':'DualRNN-Oracle', 'setting':'oracle', **m_dual},
    {'model':'FeatSim-Oracle', 'setting':'oracle', **m_fs},
]).to_csv(out, index=False)
print(f'Saved: {out}')
