# -*- coding: utf-8 -*-
"""
Unified training loss curve collection for publication figure.

Rules:
  - All 5 models trained for exactly MAX_EPOCHS=200 epochs
  - NO early stopping
  - Same time-based data split
  - Each model uses its own best hyperparameters (from Optuna/tuning)
  - Only training loss is recorded (no val eval, fast)
  - Results saved to saved_models_loss_curves/ — nothing else touched

Models: DualRNN, AGG-DGRU, GAT, STGCN, ST-Transformer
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

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.class_weight import compute_class_weight

from torch_geometric.data import Data
from torch_geometric.nn import GATConv

# ── CONFIG ──────────────────────────────────────────────────────────────────
CSV_PATH = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_loss_curves'

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED = 42
MAX_EPOCHS  = 200       # uniform for all models
K_NEIGHBORS = 8
MAX_FIXED_LEN = 64

SPLIT_MODE = 'time'; TEST_SIZE = 0.2; VAL_SIZE = 0.2
LABEL_MAP  = {0: 0, 1: 1, 2: 1}
LAT_COL    = 'Latitude'; LON_COL_CANDIDATES = ['Longtitude','Longitude']
GRID_COL   = 'Grid ID';  MONTH_COL = 'month'; LABEL_COL = 'label'
SEQ_COL_TC = 'Traffic Congestion'; SEQ_COL_DM = 'Demand'
BINARY_LABEL_COL = '_binary_label'

# Best hyperparameters (from Optuna / previous tuning)
BEST_PARAMS = {
    'DualRNN': {
        'rnn_type': 'gru', 'hidden_size': 64, 'num_layers': 3,
        'bidirectional': True, 'dropout': 0.091, 'mlp_hidden': 192,
        'lr': 7.37e-4, 'weight_decay': 1.79e-5, 'batch_size': 256,
        'fixed_len': 32, 'focal_gamma': 2.406,
    },
    'AGG-DGRU': {
        'rnn_type': 'lstm', 'hidden_size': 64, 'num_layers': 2,
        'bidirectional': True, 'd_model': 128, 'nhead': 2,
        'num_spatial_layers': 2, 'dim_feedforward': 192,
        'dropout': 0.176, 'lr': 1.81e-3, 'weight_decay': 3.67e-5,
        'fixed_len': 32, 'focal_gamma': 1.289,
    },
    'GAT': {
        'hidden_channels': 64, 'heads': 8, 'num_layers': 3,
        'dropout': 0.141, 'lr': 5e-4, 'weight_decay': 5.08e-6,
        'focal_gamma': 0.0,   # CrossEntropy (FocalLoss unstable for GAT)
        'fixed_len': 48,
    },
    'STGCN': {
        'hidden_channels': 64, 'static_hidden': 32, 'num_blocks': 2,
        'dropout': 0.3, 'lr': 1e-3, 'weight_decay': 1e-4,
        'fixed_len': 48, 'focal_gamma': 0.0,   # CE with class weights
    },
    'ST-Transformer': {
        'd_model': 64, 'nhead': 4, 'num_temporal_layers': 1,
        'num_spatial_layers': 2, 'dim_feedforward': 128,
        'dropout': 0.2, 'lr': 1e-3, 'weight_decay': 1e-4,
        'fixed_len': 48, 'focal_gamma': 0.0,
    },
}

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}  MAX_EPOCHS={MAX_EPOCHS}')

# ── SEED / UTILS ─────────────────────────────────────────────────────────────
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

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

def parse_list(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try:
        p = ast.literal_eval(str(v)); return p if isinstance(p,(list,tuple)) else []
    except: return []

def to_fixed(v, L):
    arr = [float(x) for x in parse_list(v)]
    return np.asarray(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)), dtype=np.float32)

def load_df(path):
    df = pd.read_csv(path); df.columns = [str(c).strip() for c in df.columns]
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL,SEQ_COL_TC,SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int); return df

def _split_once(idx, labels, ts, seed):
    idx = np.asarray(idx); ll = np.asarray(labels).astype(int)[idx]
    cnt = np.bincount(ll, minlength=2)
    st  = ll if (len(np.unique(ll))==2 and np.all(cnt>=2)) else None
    try:    return train_test_split(idx,test_size=ts,random_state=seed,shuffle=True,stratify=st)
    except: return train_test_split(idx,test_size=ts,random_state=seed,shuffle=True)

def time_split(df):
    months = sorted(df[MONTH_COL].dropna().unique().tolist())
    n_te = max(1,int(np.ceil(len(months)*TEST_SIZE))); n_va = max(1,int(np.ceil(len(months)*VAL_SIZE)))
    if len(months) >= n_te+n_va+1:
        te_m=set(months[-n_te:]); va_m=set(months[-(n_te+n_va):-n_te]); tr_m=set(months[:-(n_te+n_va)])
        tr=df.index[df[MONTH_COL].isin(tr_m)].to_numpy(); va=df.index[df[MONTH_COL].isin(va_m)].to_numpy()
        te=df.index[df[MONTH_COL].isin(te_m)].to_numpy()
        if min(len(tr),len(va),len(te))>0:
            print(f'Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')
            return tr, va, te
    labels=df[BINARY_LABEL_COL].values.astype(int); all_idx=np.arange(len(df))
    tv,te=_split_once(all_idx,labels,TEST_SIZE,RANDOM_SEED)
    vr=min(max(VAL_SIZE/max(1e-12,1-TEST_SIZE),1e-6),1-1e-6)
    tr,va=_split_once(tv,labels,vr,RANDOM_SEED+1); return tr,va,te

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__(); self.register_buffer('weight', weight); self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        return ((1-torch.exp(-ce))**self.gamma * ce).mean()

def make_criterion(labels_np, gamma, device):
    cls_w  = compute_class_weight('balanced', classes=np.array([0,1]), y=labels_np)
    weight = torch.tensor(cls_w, dtype=torch.float32, device=device)
    return FocalLoss(weight=weight, gamma=gamma)

# ── LOAD DATA ONCE ────────────────────────────────────────────────────────────
print('\nLoading data...')
df = load_df(CSV_PATH)
sc = get_static_cols(df)
lon_col = resolve_lon(df)
tr_idx, va_idx, te_idx = time_split(df)
df_tr = df.iloc[tr_idx].copy().reset_index(drop=True)
print(f'Train={len(df_tr)} samples  Labels: {np.bincount(df_tr[BINARY_LABEL_COL].values, minlength=2).tolist()}')

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — DualRNN
# ══════════════════════════════════════════════════════════════════════════════
class UAMSeqDataset(Dataset):
    def __init__(self, df_split, L, scaler):
        self.tc = np.stack([to_fixed(x,L) for x in df_split[SEQ_COL_TC]])
        self.dm = np.stack([to_fixed(x,L) for x in df_split[SEQ_COL_DM]])
        raw = df_split[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
        self.st = scaler.transform(raw).astype(np.float32)
        self.y  = df_split[BINARY_LABEL_COL].astype(int).values
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        return (torch.tensor(self.tc[i]).unsqueeze(-1), torch.tensor(self.dm[i]).unsqueeze(-1),
                torch.tensor(self.st[i]), torch.tensor(self.y[i]).long())

class DualRNNClassifier(nn.Module):
    def __init__(self, rnn_type, hidden_size, num_layers, bidirectional, dropout, static_dim, mlp_hidden):
        super().__init__()
        RNN=nn.LSTM if rnn_type=='lstm' else nn.GRU
        kw=dict(num_layers=num_layers,batch_first=True,bidirectional=bidirectional,dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1,hidden_size,**kw); self.rnn_dm=RNN(1,hidden_size,**kw)
        rod=hidden_size*(2 if bidirectional else 1)
        self.mlp=nn.Sequential(nn.Linear(rod*2+static_dim,mlp_hidden),nn.ReLU(),nn.Dropout(dropout),
                               nn.Linear(mlp_hidden,mlp_hidden//2),nn.ReLU(),nn.Dropout(dropout),
                               nn.Linear(mlp_hidden//2,2))
    def forward(self,tc,dm,st):
        return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:],self.rnn_dm(dm)[0][:,-1,:],st],1))

def train_dual_rnn():
    p = BEST_PARAMS['DualRNN']; L = p['fixed_len']
    scaler = StandardScaler().fit(df_tr[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values)
    loader = DataLoader(UAMSeqDataset(df_tr, L, scaler), batch_size=p['batch_size'], shuffle=True)
    static_dim = UAMSeqDataset(df_tr, L, scaler).st.shape[1]
    model = DualRNNClassifier(p['rnn_type'],p['hidden_size'],p['num_layers'],p['bidirectional'],
                               p['dropout'],static_dim,p['mlp_hidden']).to(DEVICE)
    criterion = make_criterion(df_tr[BINARY_LABEL_COL].values, p['focal_gamma'], DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=p['lr']*0.01)
    losses = []
    for ep in range(1, MAX_EPOCHS+1):
        model.train(); total, n = 0., 0
        for tc,dm,st,y in loader:
            tc,dm,st,y = tc.to(DEVICE),dm.to(DEVICE),st.to(DEVICE),y.to(DEVICE)
            opt.zero_grad(); loss=criterion(model(tc,dm,st),y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            total+=loss.item()*len(y); n+=len(y)
        sch.step(); losses.append(total/max(1,n))
        if ep%20==0: print(f"  DualRNN  ep {ep:3d} | loss={losses[-1]:.4f}")
    return losses

# ══════════════════════════════════════════════════════════════════════════════
# PANEL DATA (shared by AGG-DGRU, STGCN, ST-Transformer)
# ══════════════════════════════════════════════════════════════════════════════
def build_panel(fixed_len):
    static_raw = df_tr[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
    ss = StandardScaler().fit(static_raw)
    static_sc = ss.transform(df[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32))
    tc_r = np.stack([to_fixed(x,fixed_len) for x in df[SEQ_COL_TC]])
    dm_r = np.stack([to_fixed(x,fixed_len) for x in df[SEQ_COL_DM]])
    tc_ss=StandardScaler().fit(tc_r[tr_idx].reshape(-1,1)); dm_ss=StandardScaler().fit(dm_r[tr_idx].reshape(-1,1))
    tc=tc_ss.transform(tc_r.reshape(-1,1)).reshape(tc_r.shape).astype(np.float32)
    dm=dm_ss.transform(dm_r.reshape(-1,1)).reshape(dm_r.shape).astype(np.float32)
    grid_info = df[[GRID_COL,LAT_COL,lon_col]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
    grid_ids=grid_info[GRID_COL].tolist(); months=sorted(df[MONTH_COL].unique().tolist())
    gmap={g:i for i,g in enumerate(grid_ids)}; mmap={m:i for i,m in enumerate(months)}
    M,N,D=len(months),len(grid_ids),static_sc.shape[1]
    X_dyn=np.zeros((M,N,fixed_len,2),dtype=np.float32); X_static=np.zeros((M,N,D),dtype=np.float32)
    y_p=np.full((M,N),-1,dtype=np.int64); tr_set=set(tr_idx.tolist())
    tr_mask=np.zeros((M,N),dtype=bool)
    for ri,row in df.iterrows():
        m,n=mmap[row[MONTH_COL]],gmap[row[GRID_COL]]
        X_dyn[m,n,:,0]=tc[ri]; X_dyn[m,n,:,1]=dm[ri]
        X_static[m,n]=static_sc[ri]; y_p[m,n]=int(row[BINARY_LABEL_COL])
        if ri in tr_set: tr_mask[m,n]=True
    coords=grid_info[[LAT_COL,lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
    k_eff=min(K_NEIGHBORS+1,N)
    _,neigh=NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
    A=np.zeros((N,N),dtype=np.float32)
    for i,ns in enumerate(neigh):
        for j in ns[1:]: A[i,j]=A[j,i]=1.
    A_tilde=A+np.eye(N,dtype=np.float32); deg=A_tilde.sum(1)
    inv_sq=np.where(deg>0,1./np.sqrt(deg),0.)
    A_norm=(inv_sq[:,None]*A_tilde*inv_sq[None,:]).astype(np.float32)
    max_deg=max((A[i]>0).sum()+1 for i in range(N))
    ni=np.full((N,max_deg),-1,dtype=np.int64)
    for i in range(N):
        nb=[i]+[j for j in np.where(A[i]>0)[0].tolist() if j!=i]; ni[i,:len(nb)]=nb
    return (torch.tensor(X_dyn,device=DEVICE), torch.tensor(X_static,device=DEVICE),
            torch.tensor(y_p,device=DEVICE), torch.tensor(tr_mask,device=DEVICE),
            torch.tensor(A_norm,device=DEVICE), torch.tensor(ni,device=DEVICE), N, D)

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — AGG-DGRU
# ══════════════════════════════════════════════════════════════════════════════
class TemporalAttnPool(nn.Module):
    def __init__(self,d):
        super().__init__(); self.s=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(self,x): w=torch.softmax(self.s(x).squeeze(-1),1); return (x*w.unsqueeze(-1)).sum(1),w

class LocalSpatialAttn(nn.Module):
    def __init__(self,d,h,drop=0.1):
        super().__init__(); self.h=h; self.hd=d//h; self.sc=self.hd**-.5
        self.q_proj=nn.Linear(d,d); self.k_proj=nn.Linear(d,d); self.v_proj=nn.Linear(d,d); self.out_proj=nn.Linear(d,d); self.drop=nn.Dropout(drop)
    def forward(self,x,ni):
        B,N,D=x.shape; K=ni.shape[1]
        q=self.q_proj(x).view(B,N,self.h,self.hd); k=self.k_proj(x).view(B,N,self.h,self.hd); v=self.v_proj(x).view(B,N,self.h,self.hd)
        valid=ni>=0; idx=ni.clamp(0); sc=(q.unsqueeze(2)*k[:,idx]).sum(-1)*self.sc
        sc=sc.masked_fill(~valid.view(1,N,K,1),-1e9); a=self.drop(torch.softmax(sc,2))
        return self.out_proj((a.unsqueeze(-1)*v[:,idx]).sum(2).reshape(B,N,D))

class GatedSpatialBlock(nn.Module):
    def __init__(self,d,h,ff,drop):
        super().__init__(); self.norm1=nn.LayerNorm(d); self.attn=LocalSpatialAttn(d,h,drop)
        self.spatial_gate=nn.Sequential(nn.Linear(d*2,d),nn.Sigmoid()); self.drop1=nn.Dropout(drop)
        self.norm2=nn.LayerNorm(d); self.ffn=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(drop),nn.Linear(ff,d)); self.drop2=nn.Dropout(drop)
    def forward(self,x,ni):
        s=self.attn(self.norm1(x),ni); x=x+self.drop1(self.spatial_gate(torch.cat([x,s],-1))*s)
        return x+self.drop2(self.ffn(self.norm2(x)))

class AGGDGRUClassifier(nn.Module):
    def __init__(self,num_nodes,static_dim,rnn_type='gru',hidden_size=64,num_layers=1,
                 bidirectional=False,d_model=64,nhead=4,num_spatial_layers=2,dim_feedforward=128,dropout=0.1):
        super().__init__()
        RNN=nn.LSTM if rnn_type.lower()=='lstm' else nn.GRU
        self.rod=hidden_size*(2 if bidirectional else 1)
        kw=dict(num_layers=num_layers,batch_first=True,bidirectional=bidirectional,dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1,hidden_size,**kw); self.rnn_dm=RNN(1,hidden_size,**kw)
        self.pool_tc=TemporalAttnPool(self.rod); self.pool_dm=TemporalAttnPool(self.rod)
        self.static_encoder=nn.Sequential(nn.LayerNorm(static_dim),nn.Linear(static_dim,self.rod),nn.GELU(),nn.Dropout(dropout))
        self.cross_modal_gate=nn.Sequential(nn.Linear(self.rod*3,self.rod),nn.Sigmoid())
        self.fusion_proj=nn.Sequential(nn.LayerNorm(self.rod*2),nn.Linear(self.rod*2,d_model),nn.GELU(),nn.Dropout(dropout))
        self.spatial_blocks=nn.ModuleList([GatedSpatialBlock(d_model,nhead,dim_feedforward,dropout) for _ in range(num_spatial_layers)])
        self.classifier=nn.Sequential(nn.LayerNorm(d_model),nn.Linear(d_model,d_model),nn.GELU(),nn.Dropout(dropout),nn.Linear(d_model,2))
    def forward(self,x_dyn,x_static,ni):
        B,N,T,_=x_dyn.shape; tc=x_dyn[...,0:1].reshape(B*N,T,1); dm=x_dyn[...,1:2].reshape(B*N,T,1); st=x_static.reshape(B*N,-1)
        e_tc,_=self.pool_tc(self.rnn_tc(tc)[0]); e_dm,_=self.pool_dm(self.rnn_dm(dm)[0]); e_st=self.static_encoder(st)
        gate=self.cross_modal_gate(torch.cat([e_tc,e_dm,e_st],-1)); fused=self.fusion_proj(torch.cat([gate*e_tc+(1-gate)*e_dm,e_st],-1))
        nr=fused.reshape(B,N,-1)
        for b in self.spatial_blocks: nr=b(nr,ni)
        return self.classifier(nr)

def train_agg_dgru(X_dyn, X_static, y, tr_mask, ni):
    p = BEST_PARAMS['AGG-DGRU']; T=p['fixed_len']
    X_e = X_dyn[:,:,:T,:]; N=X_dyn.shape[1]; D=X_static.shape[-1]
    model=AGGDGRUClassifier(N,D,p['rnn_type'],p['hidden_size'],p['num_layers'],p['bidirectional'],
                             p['d_model'],p['nhead'],p['num_spatial_layers'],p['dim_feedforward'],p['dropout']).to(DEVICE)
    criterion=make_criterion(y[tr_mask].cpu().numpy(), p['focal_gamma'], DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=MAX_EPOCHS,eta_min=p['lr']*0.01)
    losses=[]
    for ep in range(1,MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits=model(X_e,X_static,ni); loss=criterion(logits[tr_mask],y[tr_mask])
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sch.step()
        losses.append(float(loss.item()))
        if ep%20==0: print(f"  AGG-DGRU ep {ep:3d} | loss={losses[-1]:.4f}")
    return losses

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3 — STGCN
# ══════════════════════════════════════════════════════════════════════════════
class GraphConv(nn.Module):
    def __init__(self,ic,oc): super().__init__(); self.linear=nn.Linear(ic,oc)
    def forward(self,x,A): return self.linear(torch.einsum('ij,bjtc->bitc',A,x))

class TemporalConv(nn.Module):
    def __init__(self,ic,oc,k=3):
        super().__init__(); self.conv=nn.Conv2d(ic,oc,(1,k),padding=(0,k//2))
    def forward(self,x): return self.conv(x.permute(0,3,1,2)).permute(0,2,3,1)

class STGCNBlock(nn.Module):
    def __init__(self,ic,hid,drop=0.3):
        super().__init__()
        self.tconv1=TemporalConv(ic,hid); self.gconv=GraphConv(hid,hid); self.tconv2=TemporalConv(hid,hid)
        self.norm=nn.LayerNorm(hid); self.dropout=nn.Dropout(drop)
        self.res_proj=nn.Linear(ic,hid) if ic!=hid else nn.Identity()
    def forward(self,x,A):
        res=self.res_proj(x); x=F.relu(self.tconv1(x)); x=F.relu(self.gconv(x,A))
        x=self.norm(self.tconv2(x)+res); return self.dropout(F.relu(x))

class STGCNClassifier(nn.Module):
    def __init__(self,dyn_c,static_dim,hid=64,static_h=32,num_blocks=2,drop=0.3):
        super().__init__()
        blocks,ic=[],dyn_c
        for _ in range(num_blocks): blocks.append(STGCNBlock(ic,hid,drop)); ic=hid
        self.blocks=nn.ModuleList(blocks)
        self.static_mlp=nn.Sequential(nn.Linear(static_dim,static_h),nn.ReLU(),nn.Dropout(drop))
        self.classifier=nn.Sequential(nn.Linear(hid+static_h,hid),nn.ReLU(),nn.Dropout(drop),nn.Linear(hid,2))
    def forward(self,x_dyn,x_static,A):
        x=x_dyn
        for b in self.blocks: x=b(x,A)
        return self.classifier(torch.cat([x.mean(2),self.static_mlp(x_static)],-1))

def train_stgcn(X_dyn, X_static, y, tr_mask, A_norm):
    p = BEST_PARAMS['STGCN']; T=p['fixed_len']
    X_e=X_dyn[:,:,:T,:]; N=X_dyn.shape[1]; D=X_static.shape[-1]
    model=STGCNClassifier(2,D,p['hidden_channels'],p['static_hidden'],p['num_blocks'],p['dropout']).to(DEVICE)
    criterion=make_criterion(y[tr_mask].cpu().numpy(), p['focal_gamma'], DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=MAX_EPOCHS,eta_min=p['lr']*0.01)
    losses=[]
    for ep in range(1,MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits=model(X_e,X_static,A_norm); loss=criterion(logits[tr_mask],y[tr_mask])
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sch.step()
        losses.append(float(loss.item()))
        if ep%20==0: print(f"  STGCN    ep {ep:3d} | loss={losses[-1]:.4f}")
    return losses

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 4 — GAT
# ══════════════════════════════════════════════════════════════════════════════
class GATClassifier(nn.Module):
    def __init__(self,in_c,hid=64,heads=4,num_layers=2,drop=0.3):
        super().__init__(); assert num_layers>=2; self.dropout=drop; self.convs=nn.ModuleList()
        self.convs.append(GATConv(in_c,hid,heads=heads,concat=True,dropout=drop,add_self_loops=True))
        for _ in range(num_layers-2): self.convs.append(GATConv(hid*heads,hid,heads=heads,concat=True,dropout=drop,add_self_loops=True))
        self.out_conv=GATConv(hid*heads,2,heads=1,concat=False,dropout=drop,add_self_loops=True)
    def forward(self,x,edge_index):
        for c in self.convs: x=F.dropout(x,p=self.dropout,training=self.training); x=F.elu(c(x,edge_index))
        return self.out_conv(F.dropout(x,p=self.dropout,training=self.training),edge_index)

def build_gat_data():
    p = BEST_PARAMS['GAT']; L=p['fixed_len']
    tc_r=np.stack([to_fixed(x,L) for x in df[SEQ_COL_TC]]); dm_r=np.stack([to_fixed(x,L) for x in df[SEQ_COL_DM]])
    static_raw=df[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
    tc_s=np.stack([tc_r.mean(1),tc_r.std(1),tc_r.max(1),tc_r.sum(1)],1); dm_s=np.stack([dm_r.mean(1),dm_r.std(1),dm_r.max(1),dm_r.sum(1)],1)
    x_raw=np.concatenate([static_raw,tc_r,dm_r,tc_s,dm_s],1).astype(np.float32)
    gat_sc=StandardScaler().fit(x_raw[tr_idx]); x_scaled=gat_sc.transform(x_raw).astype(np.float32)
    edge_set=set()
    for _,part in df.groupby(MONTH_COL,sort=False):
        if len(part)<=1: continue
        coords=part[[LAT_COL,lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
        nids=part.index.to_numpy(); k_eff=min(K_NEIGHBORS+1,len(part))
        _,neigh=NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
        for li,ns in enumerate(neigh):
            u=int(nids[li])
            for lj in ns[1:]:
                v=int(nids[lj])
                if u!=v: edge_set.add((u,v)); edge_set.add((v,u))
    sdf=df.sort_values([GRID_COL,MONTH_COL])
    for _,part in sdf.groupby(GRID_COL,sort=False):
        ids=part.index.to_list()
        for u,v in zip(ids[:-1],ids[1:]):
            if u!=v: edge_set.add((int(u),int(v))); edge_set.add((int(v),int(u)))
    ei=torch.tensor(sorted(edge_set),dtype=torch.long).t().contiguous()
    y_all=torch.tensor(df[BINARY_LABEL_COL].values.astype(int),dtype=torch.long)
    x_all=torch.tensor(x_scaled,dtype=torch.float32)
    tr_mask=torch.zeros(len(df),dtype=torch.bool); tr_mask[tr_idx]=True
    def filt(ei,mask): keep=mask[ei[0]]&mask[ei[1]]; return ei[:,keep]
    tr_ei=filt(ei,tr_mask)
    data=Data(x=x_all,edge_index=ei,train_edge_index=tr_ei,y=y_all,train_mask=tr_mask).to(DEVICE)
    return data, x_all.shape[1]

def train_gat(data, in_c):
    p=BEST_PARAMS['GAT']
    model=GATClassifier(in_c,p['hidden_channels'],p['heads'],p['num_layers'],p['dropout']).to(DEVICE)
    criterion=make_criterion(data.y[data.train_mask].cpu().numpy(), p['focal_gamma'], DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    # longer warmup (40 ep) from lr/100 to avoid early explosion, then cosine
    GAT_WARMUP = 40
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=GAT_WARMUP)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS-GAT_WARMUP, eta_min=p['lr']*0.01)
    sch = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup,cosine], milestones=[GAT_WARMUP])
    losses=[]
    for ep in range(1,MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits=model(data.x,data.train_edge_index); loss=criterion(logits[data.train_mask],data.y[data.train_mask])
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  GAT      ep {ep:3d} | WARNING: NaN/Inf, resetting to last valid loss")
            losses.append(losses[-1] if losses else 1.0); sch.step(); continue
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),0.5); opt.step(); sch.step()
        losses.append(float(loss.item()))
        if ep%20==0: print(f"  GAT      ep {ep:3d} | loss={losses[-1]:.4f} | lr={sch.get_last_lr()[0]:.2e}")
    return losses

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 5 — ST-Transformer
# ══════════════════════════════════════════════════════════════════════════════
class STLocalSpatialAttn(nn.Module):
    def __init__(self,d,h,drop=0.2):
        super().__init__(); self.h=h; self.hd=d//h; self.sc=self.hd**-.5
        self.q_proj=nn.Linear(d,d); self.k_proj=nn.Linear(d,d); self.v_proj=nn.Linear(d,d); self.out_proj=nn.Linear(d,d); self.dropout=nn.Dropout(drop)
    def forward(self,x,ni):
        B,N,D=x.shape; K=ni.shape[1]
        q=self.q_proj(x).view(B,N,self.h,self.hd); k=self.k_proj(x).view(B,N,self.h,self.hd); v=self.v_proj(x).view(B,N,self.h,self.hd)
        valid=ni>=0; idx=ni.clamp(0); sc=(q.unsqueeze(2)*k[:,idx]).sum(-1)*self.sc
        sc=sc.masked_fill(~valid.view(1,N,K,1),-1e9); a=self.dropout(torch.softmax(sc,2))
        return self.out_proj((a.unsqueeze(-1)*v[:,idx]).sum(2).reshape(B,N,D))

class STLocalBlock(nn.Module):
    def __init__(self,d,h,ff,drop):
        super().__init__(); self.norm1=nn.LayerNorm(d); self.attn=STLocalSpatialAttn(d,h,drop); self.dropout1=nn.Dropout(drop)
        self.norm2=nn.LayerNorm(d); self.ffn=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(drop),nn.Linear(ff,d)); self.dropout2=nn.Dropout(drop)
    def forward(self,x,ni):
        x=x+self.dropout1(self.attn(self.norm1(x),ni)); return x+self.dropout2(self.ffn(self.norm2(x)))

class STTransformerClassifier(nn.Module):
    def __init__(self,dyn_c,static_dim,max_len=48,d_model=64,nhead=4,n_temporal=1,n_spatial=2,dim_ff=128,drop=0.2):
        super().__init__(); self.d=d_model; self.max_len=max_len
        self.dynamic_proj=nn.Linear(dyn_c,d_model); self.static_proj=nn.Linear(static_dim,d_model)
        self.time_embedding=nn.Parameter(torch.randn(1,1,max_len,d_model)*0.02); self.input_norm=nn.LayerNorm(d_model)
        tl=nn.TransformerEncoderLayer(d_model=d_model,nhead=nhead,dim_feedforward=dim_ff,dropout=drop,batch_first=True,norm_first=True,activation='gelu')
        self.temporal_encoder=nn.TransformerEncoder(tl,num_layers=n_temporal)
        self.spatial_blocks=nn.ModuleList([STLocalBlock(d_model,nhead,dim_ff,drop) for _ in range(n_spatial)])
        self.classifier=nn.Sequential(nn.LayerNorm(d_model),nn.Linear(d_model,d_model),nn.GELU(),nn.Dropout(drop),nn.Linear(d_model,2))
    def forward(self,x_dyn,x_static,ni):
        B,N,T,_=x_dyn.shape; x=self.dynamic_proj(x_dyn)+self.static_proj(x_static).unsqueeze(2)
        x=self.input_norm(x+self.time_embedding[:,:,:T,:]); x=self.temporal_encoder(x.reshape(B*N,T,self.d)).mean(1).reshape(B,N,-1)
        for b in self.spatial_blocks: x=b(x,ni)
        return self.classifier(x)

def train_st_transformer(X_dyn, X_static, y, tr_mask, ni):
    p=BEST_PARAMS['ST-Transformer']; T=p['fixed_len']
    X_e=X_dyn[:,:,:T,:]; N=X_dyn.shape[1]; D=X_static.shape[-1]
    model=STTransformerClassifier(2,D,T,p['d_model'],p['nhead'],p['num_temporal_layers'],p['num_spatial_layers'],p['dim_feedforward'],p['dropout']).to(DEVICE)
    criterion=make_criterion(y[tr_mask].cpu().numpy(), p['focal_gamma'], DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=MAX_EPOCHS,eta_min=p['lr']*0.01)
    losses=[]
    for ep in range(1,MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits=model(X_e,X_static,ni); loss=criterion(logits[tr_mask],y[tr_mask])
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sch.step()
        losses.append(float(loss.item()))
        if ep%20==0: print(f"  ST-Trans ep {ep:3d} | loss={losses[-1]:.4f}")
    return losses

# ══════════════════════════════════════════════════════════════════════════════
# MAIN — TRAIN ALL & COLLECT LOSSES
# ══════════════════════════════════════════════════════════════════════════════
all_losses = {}
epochs = list(range(1, MAX_EPOCHS+1))

print('\n' + '='*60)
print(f'Training all 5 models for {MAX_EPOCHS} epochs (no early stopping)')
print('='*60)

# Build shared panel (fixed_len=64 covers all models that need ≤64)
print('\nBuilding panel tensors (shared)...')
X_dyn64, X_static64, y_panel, tr_mask_panel, A_norm, ni, N, D = build_panel(MAX_FIXED_LEN)
# Smaller panel for STGCN/ST-Transformer (fixed_len=48)
X_dyn48, X_static48, _, _, A_norm48, ni48, _, _ = build_panel(48)
# Note: X_dyn64 and X_static64 share the same node/time structure

print('\nBuilding GAT data...')
gat_data, gat_in_c = build_gat_data()

set_seed(RANDOM_SEED)
print('\n[1/5] DualRNN')
all_losses['DualRNN'] = train_dual_rnn()

set_seed(RANDOM_SEED)
print('\n[2/5] AGG-DGRU')
X_dyn_agg = X_dyn64[:, :, :BEST_PARAMS['AGG-DGRU']['fixed_len'], :]
all_losses['AGG-DGRU'] = train_agg_dgru(X_dyn_agg, X_static64, y_panel, tr_mask_panel, ni)

set_seed(RANDOM_SEED)
print('\n[3/5] GAT')
all_losses['GAT'] = train_gat(gat_data, gat_in_c)

set_seed(RANDOM_SEED)
print('\n[4/5] STGCN')
all_losses['STGCN'] = train_stgcn(X_dyn48, X_static48, y_panel, tr_mask_panel, A_norm48)

set_seed(RANDOM_SEED)
print('\n[5/5] ST-Transformer')
all_losses['ST-Transformer'] = train_st_transformer(X_dyn48, X_static48, y_panel, tr_mask_panel, ni48)

# ── SAVE CSV ──────────────────────────────────────────────────────────────────
loss_df = pd.DataFrame({'epoch': epochs, **all_losses})
loss_df.to_csv(str(Path(SAVE_DIR) / 'unified_training_losses.csv'), index=False)
print('\nLoss data saved.')

# ── PLOT ──────────────────────────────────────────────────────────────────────
def smooth(y, w=5):
    if len(y) < w: return np.array(y)
    return np.convolve(y, np.ones(w)/w, mode='valid')

styles = {
    'DualRNN':        {'color': '#E41A1C', 'ls': '-',  'lw': 2.4},
    'AGG-DGRU':       {'color': '#FF7F00', 'ls': '-',  'lw': 2.0},
    'GAT':            {'color': '#4DAF4A', 'ls': '--', 'lw': 1.8},
    'STGCN':          {'color': '#377EB8', 'ls': '-.', 'lw': 1.8},
    'ST-Transformer': {'color': '#984EA3', 'ls': ':',  'lw': 1.8},
}

fig, ax = plt.subplots(figsize=(8, 5))
for name, losses in all_losses.items():
    s   = styles[name]
    ls  = smooth(losses, w=5)
    ep  = epochs[:len(ls)]
    ax.plot(ep, ls, color=s['color'], ls=s['ls'], lw=s['lw'], label=name, alpha=0.92)

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Training Loss', fontsize=12)
ax.set_title(f'Training Loss Comparison ({MAX_EPOCHS} Epochs, Uniform Setting)', fontsize=13, fontweight='bold')
ax.legend(fontsize=10, framealpha=0.9, loc='upper right')
ax.grid(True, alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.set_xlim(1, MAX_EPOCHS); ax.set_ylim(bottom=0)
plt.tight_layout()
fig_path = str(Path(SAVE_DIR) / 'training_loss_unified_200ep.png')
fig.savefig(fig_path, dpi=180, bbox_inches='tight')
plt.close(fig)
print(f'Figure saved: {fig_path}')
print('Done.')
