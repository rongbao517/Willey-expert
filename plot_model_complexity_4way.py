"""
4-Model Complexity Comparison:
  1. STTransformer (no leak / no node embedding)
  2. AGG-DGRU Optuna (LSTM, bidirectional, best trial)
  3. STGCN
  4. GAT

Metrics: parameter count, model size (MB), inference time, training step time, estimated FLOPs.
Output: model_complexity_4way.png + model_complexity_4way.csv
"""
import ast, os, random, time, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from torch_geometric.nn import GATConv
from torch_geometric.data import Data

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

BASE       = Path("/home/b5by/zhirong.b5by/work/willey revise")
CSV_PATH   = str(BASE / "Beijing Data_V2_Calendar (2).csv")
OUT_PNG    = str(BASE / "model_complexity_4way.png")
OUT_CSV    = str(BASE / "model_complexity_4way.csv")
DEVICE     = "cpu"
FIXED_LEN  = 48
K_NEIGH    = 8
LAT_COL    = "Latitude"
LON_CANDS  = ["Longtitude", "Longitude"]
GRID_COL   = "Grid ID"; MONTH_COL = "month"; LABEL_COL = "label"
SEQ_TC     = "Traffic Congestion"; SEQ_DM = "Demand"; BIN_COL = "_bl"

# ── data helpers ──────────────────────────────────────────────────────
def resolve_lon(df):
    for c in LON_CANDS:
        if c in df.columns: return c
    raise ValueError("lon col not found")

def parse_list(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try: return ast.literal_eval(str(v))
    except: return []

def to_seq(v, L=FIXED_LEN):
    v = [float(x) for x in parse_list(v)]
    return np.asarray((v[:L] if len(v) >= L else v + [0.]*(L-len(v))), dtype=np.float32)

def get_static_cols(df):
    lon = resolve_lon(df)
    cands = [LAT_COL, lon, "Area Type", "Dist_km", "Avg_House_Price",
             "month_sin", "month_cos", "Avg_Temp", "Avg_Wind_km_h",
             "Avg_Humidity_%", "Avg_Visibility_km", "Avg_Cloud_%", "Avg_Shortwave_W_m2"]
    return [c for c in cands if c in df.columns]

def load_data():
    df = pd.read_csv(CSV_PATH); df.columns = [str(c).strip() for c in df.columns]
    lon = resolve_lon(df)
    df[BIN_COL] = df[LABEL_COL].map({0:0,1:1,2:1})
    df = df.dropna(subset=[BIN_COL, SEQ_TC, SEQ_DM]).copy().reset_index(drop=True)
    df[BIN_COL] = df[BIN_COL].astype(int)
    df = df.drop_duplicates([GRID_COL, MONTH_COL], keep="first").reset_index(drop=True)

    months = sorted(df[MONTH_COL].unique()); M = len(months)
    n_t = max(1, int(np.ceil(M*0.2))); n_v = max(1, int(np.ceil(M*0.2)))
    trm = set(months[:-(n_t+n_v)])
    tri = df.index[df[MONTH_COL].isin(trm)].to_numpy()

    sc_cols = get_static_cols(df)
    D = len(sc_cols)
    sr = (df[sc_cols].apply(pd.to_numeric, errors="coerce")
          .replace([np.inf,-np.inf], np.nan).fillna(0.).values.astype(np.float32))
    sr = StandardScaler().fit(sr[tri]).transform(sr).astype(np.float32)

    tc = np.stack([to_seq(x) for x in df[SEQ_TC]])
    dm = np.stack([to_seq(x) for x in df[SEQ_DM]])
    tc = StandardScaler().fit(tc[tri].reshape(-1,1)).transform(tc.reshape(-1,1)).reshape(tc.shape).astype(np.float32)
    dm = StandardScaler().fit(dm[tri].reshape(-1,1)).transform(dm.reshape(-1,1)).reshape(dm.shape).astype(np.float32)

    gi = (df[[GRID_COL, LAT_COL, lon]].drop_duplicates(GRID_COL)
          .sort_values(GRID_COL).reset_index(drop=True))
    gids = gi[GRID_COL].tolist(); g2i = {g:i for i,g in enumerate(gids)}
    m2i  = {m:i for i,m in enumerate(months)}
    N = len(gids)

    Xd = np.zeros((M, N, FIXED_LEN, 2), dtype=np.float32)
    Xs = np.zeros((M, N, D), dtype=np.float32)
    for ri, row in df.iterrows():
        mi = m2i[row[MONTH_COL]]; ni = g2i[row[GRID_COL]]
        Xd[mi,ni,:,0] = tc[ri]; Xd[mi,ni,:,1] = dm[ri]; Xs[mi,ni] = sr[ri]

    coords = gi[[LAT_COL, lon]].apply(pd.to_numeric, errors="coerce").fillna(0.).values
    nbrs = NearestNeighbors(n_neighbors=min(K_NEIGH+1, N), metric="euclidean").fit(coords)
    _, neigh = nbrs.kneighbors(coords)
    A = np.zeros((N, N), dtype=np.float32)
    for i, ns in enumerate(neigh):
        for j in ns[1:]:
            A[i,int(j)] = 1.; A[int(j),i] = 1.

    nl = []
    for i in range(N):
        ns = np.where(A[i] > 0)[0].astype(int).tolist()
        nl.append([i] + [j for j in ns if j != i])
    md = max(len(x) for x in nl)
    nb_idx = np.full((N, md), -1, dtype=np.int64)
    for i, ns in enumerate(nl): nb_idx[i,:len(ns)] = ns
    nb_t = torch.tensor(nb_idx, dtype=torch.long)
    K_avg = float((nb_t >= 0).float().sum(1).mean().item())

    # dense normalized adj for STGCN
    deg = A.sum(1, keepdims=True).clip(min=1.)
    A_norm = torch.tensor(A / deg, dtype=torch.float32)

    # flat GAT features: static + TC full seq + DM full seq + TC stats + DM stats
    tc_stats = np.stack([tc.mean(1), tc.std(1), tc.max(1), tc.sum(1)], axis=1)
    dm_stats = np.stack([dm.mean(1), dm.std(1), dm.max(1), dm.sum(1)], axis=1)
    gat_x_row = np.concatenate([sr, tc, dm, tc_stats, dm_stats], axis=1)  # [total_rows, features]
    # Build monthly flat graph: each month gives N nodes
    gat_x_list = []; gat_y_list = []; gat_ei_list = []
    for mi in range(M):
        base = mi * N
        gat_x_list.append(gat_x_row[df[df[MONTH_COL] == months[mi]].index])
        n_this = min(N, len(gat_x_list[-1]))
        # KNN edges for this month slice
        coords_m = coords[:n_this]
        kk = min(K_NEIGH+1, n_this)
        nbrs_m = NearestNeighbors(n_neighbors=kk, metric="euclidean").fit(coords_m)
        _, neigh_m = nbrs_m.kneighbors(coords_m)
        src, dst = [], []
        for i, ns in enumerate(neigh_m):
            for j in ns[1:]:
                src.append(base+i); dst.append(base+int(j))
                src.append(base+int(j)); dst.append(base+i)
        gat_ei_list += list(zip(src, dst))
    # Use full flat graph (all months at once = single batch)
    # Simplified: use one month as representative for timing
    gat_x_1month = torch.tensor(gat_x_row[:N], dtype=torch.float32)
    src1, dst1 = [], []
    for i, ns in enumerate(neigh):
        for j in ns[1:]:
            src1.append(i); dst1.append(int(j))
            src1.append(int(j)); dst1.append(i)
    ei_1m = torch.tensor(list(set(map(tuple, [sorted(e) for e in zip(src1,dst1)]))), dtype=torch.long).T
    # undirected unique edges
    pairs = set()
    for i, ns in enumerate(neigh):
        for j in ns[1:]:
            u,v = min(i,int(j)), max(i,int(j))
            pairs.add((u,v))
    srcs, dsts = zip(*pairs) if pairs else ([],[])
    gat_ei = torch.tensor([list(srcs)+list(dsts), list(dsts)+list(srcs)], dtype=torch.long)
    gat_data = Data(x=gat_x_1month, edge_index=gat_ei)
    # Full M-month flat version for fair timing
    all_x = []
    for mi in range(M):
        rows = df[df[MONTH_COL]==months[mi]]
        x_m = np.zeros((N, gat_x_row.shape[1]), dtype=np.float32)
        for ri2, row2 in rows.iterrows():
            ni2 = g2i[row2[GRID_COL]]
            if ni2 < N:
                x_m[ni2] = gat_x_row[ri2]
        all_x.append(x_m)
    gat_x_full = torch.tensor(np.concatenate(all_x, axis=0), dtype=torch.float32)
    # Build full edge_index with M*N nodes
    pairs_full = set()
    for mi in range(M):
        off = mi * N
        for i, ns in enumerate(neigh):
            for j in ns[1:]:
                u,v = min(off+i, off+int(j)), max(off+i, off+int(j))
                pairs_full.add((u,v))
    if pairs_full:
        sf, df2 = zip(*pairs_full)
        gat_ei_full = torch.tensor([list(sf)+list(df2), list(df2)+list(sf)], dtype=torch.long)
    else:
        gat_ei_full = torch.zeros((2,0), dtype=torch.long)
    gat_data_full = Data(x=gat_x_full, edge_index=gat_ei_full)

    return dict(
        Xd=torch.tensor(Xd), Xs=torch.tensor(Xs), nb=nb_t,
        A_norm=A_norm, M=M, N=N, T=FIXED_LEN, D=D, K_avg=K_avg,
        gat_data=gat_data, gat_data_full=gat_data_full,
        gat_in_channels=gat_x_row.shape[1],
    )

# ── Model definitions ─────────────────────────────────────────────────

# 1) LocalSpatialAttention (shared across STT & AGG-DGRU)
class LocalSpatialAttention(nn.Module):
    def __init__(self, d, nh, dr=0.):
        super().__init__()
        self.nh=nh; self.hd=d//nh; self.sc=self.hd**-.5
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d)
        self.v=nn.Linear(d,d); self.o=nn.Linear(d,d)
        self.dp=nn.Dropout(dr)
    def forward(self, x, ni):
        B,N,D=x.shape; K=ni.shape[1]
        q=self.q(x).view(B,N,self.nh,self.hd)
        k=self.k(x).view(B,N,self.nh,self.hd)
        v=self.v(x).view(B,N,self.nh,self.hd)
        si=ni.clamp(0); kn=k[:,si]; vn=v[:,si]
        sc=(q.unsqueeze(2)*kn).sum(-1)*self.sc
        sc=sc.masked_fill(~(ni>=0).view(1,N,K,1), -1e9)
        a=self.dp(torch.softmax(sc, 2))
        return self.o((a.unsqueeze(-1)*vn).sum(2).reshape(B,N,D))

class LocalSpatialTransformerBlock(nn.Module):
    def __init__(self, d, nh, ff, dr):
        super().__init__()
        self.n1=nn.LayerNorm(d); self.at=LocalSpatialAttention(d,nh,dr); self.d1=nn.Dropout(dr)
        self.n2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(dr),nn.Linear(ff,d)); self.d2=nn.Dropout(dr)
    def forward(self, x, ni):
        x=x+self.d1(self.at(self.n1(x),ni))
        return x+self.d2(self.ff(self.n2(x)))

# Model 1: STTransformer No-Leak
class STTransformerNoLeak(nn.Module):
    def __init__(self, dc=2, ds=13, max_len=48, d=64, nh=4, ntl=1, nsl=2, ff=128, dr=0.2, nc=2):
        super().__init__()
        self.d=d; self.max_len=max_len
        self.dyn_proj=nn.Linear(dc,d); self.static_proj=nn.Linear(ds,d)
        self.te=nn.Parameter(torch.randn(1,1,max_len,d)*0.02)
        self.in_norm=nn.LayerNorm(d)
        enc=nn.TransformerEncoderLayer(d,nh,ff,dr,batch_first=True,norm_first=True,activation="gelu")
        self.tenc=nn.TransformerEncoder(enc,ntl)
        self.sblk=nn.ModuleList([LocalSpatialTransformerBlock(d,nh,ff,dr) for _ in range(nsl)])
        self.cls=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Dropout(dr),nn.Linear(d,nc))
    def forward(self, xd, xs, ni):
        B,N,T,_=xd.shape
        x=self.dyn_proj(xd)+self.static_proj(xs).unsqueeze(2)+self.te[:,:,:T,:]
        x=self.in_norm(x).reshape(B*N,T,self.d)
        x=self.tenc(x)
        nr=x.mean(1).reshape(B,N,self.d)
        for b in self.sblk: nr=b(nr,ni)
        return self.cls(nr)

# Model 2: AGG-DGRU Optuna
class TemporalAttnPool(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.sc=nn.Sequential(nn.Linear(h,h),nn.Tanh(),nn.Linear(h,1))
    def forward(self,x):
        w=torch.softmax(self.sc(x).squeeze(-1),1)
        return (x*w.unsqueeze(-1)).sum(1), w

class GatedLocalSpatialBlock(nn.Module):
    def __init__(self, d, nh, ff, dr):
        super().__init__()
        self.n1=nn.LayerNorm(d); self.at=LocalSpatialAttention(d,nh,dr)
        self.gate=nn.Sequential(nn.Linear(d*2,d),nn.Sigmoid()); self.d1=nn.Dropout(dr)
        self.n2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(dr),nn.Linear(ff,d)); self.d2=nn.Dropout(dr)
    def forward(self, x, ni):
        sp=self.at(self.n1(x),ni); g=self.gate(torch.cat([x,sp],-1))
        x=x+self.d1(g*sp)
        return x+self.d2(self.ff(self.n2(x)))

class AGGDGRUOptuna(nn.Module):
    def __init__(self, ds=13, rnn_type="lstm", h=64, nl=2, bi=True,
                 d=128, nh=2, nsl=2, ff=192, dr=0.176, nc=2):
        super().__init__()
        RNN=nn.LSTM if rnn_type=="lstm" else nn.GRU
        self.rd=h*(2 if bi else 1)
        self.rtc=RNN(1,h,num_layers=nl,batch_first=True,bidirectional=bi,dropout=dr if nl>1 else 0.)
        self.rdm=RNN(1,h,num_layers=nl,batch_first=True,bidirectional=bi,dropout=dr if nl>1 else 0.)
        self.ptc=TemporalAttnPool(self.rd); self.pdm=TemporalAttnPool(self.rd)
        self.se=nn.Sequential(nn.LayerNorm(ds),nn.Linear(ds,self.rd),nn.GELU(),nn.Dropout(dr))
        self.cg=nn.Sequential(nn.Linear(self.rd*3,self.rd),nn.Sigmoid())
        self.fp=nn.Sequential(nn.LayerNorm(self.rd*2),nn.Linear(self.rd*2,d),nn.GELU(),nn.Dropout(dr))
        self.sblk=nn.ModuleList([GatedLocalSpatialBlock(d,nh,ff,dr) for _ in range(nsl)])
        self.cls=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Dropout(dr),nn.Linear(d,nc))
    def forward(self, xd, xs, ni):
        B,N,T,_=xd.shape; BN=B*N
        tc=xd[...,0:1].reshape(BN,T,1); dm=xd[...,1:2].reshape(BN,T,1)
        st=xs.reshape(BN,-1)
        otc,_=self.rtc(tc); odm,_=self.rdm(dm)
        etc,_=self.ptc(otc); edm,_=self.pdm(odm)
        es=self.se(st)
        g=self.cg(torch.cat([etc,edm,es],-1))
        tf=g*etc+(1.-g)*edm
        f=self.fp(torch.cat([tf,es],-1)).reshape(B,N,-1)
        for b in self.sblk: f=b(f,ni)
        return self.cls(f)

# Model 3: STGCN
class GraphConv(nn.Module):
    def __init__(self, ic, oc):
        super().__init__(); self.linear=nn.Linear(ic,oc)
    def forward(self, x, A):
        return self.linear(torch.einsum("ij,bjtc->bitc", A, x))

class TemporalConv(nn.Module):
    def __init__(self, ic, oc, k=3):
        super().__init__()
        self.conv=nn.Conv2d(ic,oc,(1,k),padding=(0,k//2))
    def forward(self, x):
        return self.conv(x.permute(0,3,1,2)).permute(0,2,3,1)

class STGCNBlock(nn.Module):
    def __init__(self, ic, hc, dr=0.3):
        super().__init__()
        self.tc1=TemporalConv(ic,hc); self.gc=GraphConv(hc,hc); self.tc2=TemporalConv(hc,hc)
        self.norm=nn.LayerNorm(hc); self.drop=nn.Dropout(dr)
        self.res=nn.Linear(ic,hc) if ic!=hc else nn.Identity()
    def forward(self, x, A):
        res=self.res(x)
        x=F.relu(self.tc1(x)); x=F.relu(self.gc(x,A)); x=self.tc2(x)
        return self.drop(F.relu(self.norm(x+res)))

class STGCNModel(nn.Module):
    def __init__(self, dc=2, ds=13, hc=64, sh=32, nb=2, dr=0.3, nc=2):
        super().__init__()
        ic=dc
        blks=[]
        for _ in range(nb): blks.append(STGCNBlock(ic,hc,dr)); ic=hc
        self.blocks=nn.ModuleList(blks)
        self.smlp=nn.Sequential(nn.Linear(ds,sh),nn.ReLU(),nn.Dropout(dr))
        self.cls=nn.Sequential(nn.Linear(hc+sh,hc),nn.ReLU(),nn.Dropout(dr),nn.Linear(hc,nc))
    def forward(self, xd, xs, A):
        for b in self.blocks: xd=b(xd,A)
        te=xd.mean(2); se=self.smlp(xs)
        return self.cls(torch.cat([te,se],-1))

# Model 4: GAT (torch_geometric)
class GATModel(nn.Module):
    def __init__(self, ic, hc=64, heads=4, nl=2, dr=0.3, nc=2):
        super().__init__()
        self.dropout=dr; self.convs=nn.ModuleList()
        self.convs.append(GATConv(ic,hc,heads=heads,concat=True,dropout=dr,add_self_loops=True))
        for _ in range(nl-2):
            self.convs.append(GATConv(hc*heads,hc,heads=heads,concat=True,dropout=dr,add_self_loops=True))
        self.out=GATConv(hc*heads,nc,heads=1,concat=False,dropout=dr,add_self_loops=True)
    def forward(self, data):
        x,ei=data.x, data.edge_index
        for c in self.convs:
            x=F.dropout(x,p=self.dropout,training=self.training); x=F.elu(c(x,ei))
        return self.out(F.dropout(x,p=self.dropout,training=self.training), ei)

# ── utilities ─────────────────────────────────────────────────────────
def count_params(m):
    tot=sum(p.numel() for p in m.parameters())
    mb=sum(p.element_size()*p.numel() for p in m.parameters())/1024**2
    return tot, mb

def time_inf(fn, warmup=3, reps=8):
    with torch.no_grad():
        for _ in range(warmup): fn()
        ts=[]; [ts.append((time.perf_counter()-t0)*1000) or None
               for _ in [None]*reps for t0 in [time.perf_counter()] if not fn()]
    return np.mean(ts), np.std(ts)

def time_inf2(fn, warmup=3, reps=8):
    with torch.no_grad():
        for _ in range(warmup): fn()
    ts=[]
    for _ in range(reps):
        t0=time.perf_counter(); fn(); ts.append((time.perf_counter()-t0)*1000)
    return np.mean(ts), np.std(ts)

def time_train(model, fwd_fn, y, mask, reps=3):
    crit=nn.CrossEntropyLoss(); opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    model.train(); ts=[]
    for _ in range(reps):
        opt.zero_grad(); t0=time.perf_counter()
        logits=fwd_fn(); loss=crit(logits[mask],y[mask])
        loss.backward(); opt.step()
        ts.append((time.perf_counter()-t0)*1000)
    return np.mean(ts), np.std(ts)

def time_train_gat(model, data, y_flat, reps=3):
    crit=nn.CrossEntropyLoss(); opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    model.train(); ts=[]
    for _ in range(reps):
        opt.zero_grad(); t0=time.perf_counter()
        logits=model(data); loss=crit(logits,y_flat)
        loss.backward(); opt.step()
        ts.append((time.perf_counter()-t0)*1000)
    return np.mean(ts), np.std(ts)

# ── MAIN ──────────────────────────────────────────────────────────────
print("Loading data …"); d = load_data()
Xd=d["Xd"]; Xs=d["Xs"]; nb=d["nb"]
A_norm=d["A_norm"]; M=d["M"]; N=d["N"]; T=d["T"]; D=d["D"]
K=d["K_avg"]; gat_data=d["gat_data"]; gat_data_full=d["gat_data_full"]
gat_ic=d["gat_in_channels"]
print(f"  M={M}, N={N}, T={T}, D={D}, K_avg={K:.1f}, GAT in_ch={gat_ic}")

# Dummy labels for training step timing
y_dummy   = torch.randint(0,2,(M,N))
mask_all  = torch.ones(M,N,dtype=torch.bool)
y_gat_1m  = torch.randint(0,2,(N,))
y_gat_full= torch.randint(0,2,(M*N,))

# AGG-DGRU Optuna uses fixed_len=32 per checkpoint
T_gru = 32
Xd_gru = Xd[:,:,:T_gru,:]  # truncate to 32 steps

print("\nInstantiating models …")
stt  = STTransformerNoLeak(dc=2, ds=D, max_len=T, d=64, nh=4, ntl=1, nsl=2, ff=128, dr=0.2)
agd  = AGGDGRUOptuna(ds=D, rnn_type="lstm", h=64, nl=2, bi=True, d=128, nh=2, nsl=2, ff=192, dr=0.176)
stgcn= STGCNModel(dc=2, ds=D, hc=64, sh=32, nb=2, dr=0.3)
gat  = GATModel(ic=gat_ic, hc=64, heads=4, nl=2, dr=0.3)

# Parameters
stt_p,  stt_mb  = count_params(stt)
agd_p,  agd_mb  = count_params(agd)
stgcn_p,stgcn_mb= count_params(stgcn)
gat_p,  gat_mb  = count_params(gat)

print(f"  STT      : {stt_p:>8,} params  {stt_mb:.3f} MB")
print(f"  AGG-DGRU : {agd_p:>8,} params  {agd_mb:.3f} MB")
print(f"  STGCN    : {stgcn_p:>8,} params  {stgcn_mb:.3f} MB")
print(f"  GAT      : {gat_p:>8,} params  {gat_mb:.3f} MB")

print("\nTiming inference …")
stt.eval(); agd.eval(); stgcn.eval(); gat.eval()
stt_im,  stt_is  = time_inf2(lambda: stt(Xd,Xs,nb))
agd_im,  agd_is  = time_inf2(lambda: agd(Xd_gru,Xs,nb))
stgcn_im,stgcn_is= time_inf2(lambda: stgcn(Xd,Xs,A_norm))
gat_im,  gat_is  = time_inf2(lambda: gat(gat_data_full))
print(f"  STT      : {stt_im:.0f}±{stt_is:.0f} ms  (input: {M}×{N}×{T}×2)")
print(f"  AGG-DGRU : {agd_im:.0f}±{agd_is:.0f} ms  (input: {M}×{N}×{T_gru}×2)")
print(f"  STGCN    : {stgcn_im:.0f}±{stgcn_is:.0f} ms  (input: {M}×{N}×{T}×2)")
print(f"  GAT      : {gat_im:.0f}±{gat_is:.0f} ms  (input: {M*N} nodes, {gat_ic} feats)")

print("\nTiming training steps …")
stt_tm,  stt_ts  = time_train(stt,  lambda: stt(Xd,Xs,nb),          y_dummy,mask_all)
agd_tm,  agd_ts  = time_train(agd,  lambda: agd(Xd_gru,Xs,nb),      y_dummy,mask_all)
stgcn_tm,stgcn_ts= time_train(stgcn,lambda: stgcn(Xd,Xs,A_norm),    y_dummy,mask_all)
gat_tm,  gat_ts  = time_train_gat(gat, gat_data_full, y_gat_full)
print(f"  STT      : {stt_tm:.0f}±{stt_ts:.0f} ms/epoch")
print(f"  AGG-DGRU : {agd_tm:.0f}±{agd_ts:.0f} ms/epoch")
print(f"  STGCN    : {stgcn_tm:.0f}±{stgcn_ts:.0f} ms/epoch")
print(f"  GAT      : {gat_tm:.0f}±{gat_ts:.0f} ms/epoch")

# Per-sample latency (µs)
stt_us  = stt_im  / (M*N) * 1000
agd_us  = agd_im  / (M*N) * 1000
stgcn_us= stgcn_im/ (M*N) * 1000
gat_us  = gat_im  / (M*N) * 1000

# ── BUILD CSV ─────────────────────────────────────────────────────────
models_info = {
    "STT (no node emb)":  dict(params=stt_p,  mb=stt_mb,  inf=stt_im,  inf_s=stt_is,  tr=stt_tm,  tr_s=stt_ts,  us=stt_us,  T=T,   arch="Transformer+LocalMHA",   input="M×N×48×2+A_knn"),
    "AGG-DGRU Optuna":    dict(params=agd_p,  mb=agd_mb,  inf=agd_im,  inf_s=agd_is,  tr=agd_tm,  tr_s=agd_ts,  us=agd_us,  T=T_gru,arch="BiLSTM+AttnPool+GatedMHA",input="M×N×32×2+A_knn"),
    "STGCN":              dict(params=stgcn_p,mb=stgcn_mb,inf=stgcn_im,inf_s=stgcn_is,tr=stgcn_tm,tr_s=stgcn_ts,us=stgcn_us,T=T,   arch="Conv1D+GraphConv+Conv1D", input="M×N×48×2+A_dense"),
    "GAT":                dict(params=gat_p,  mb=gat_mb,  inf=gat_im,  inf_s=gat_is,  tr=gat_tm,  tr_s=gat_ts,  us=gat_us,  T="-", arch="GATConv×2",               input="M*N×"+str(gat_ic)),
}
rows=[]
for name, v in models_info.items():
    rows.append({"Model":name,"Params":v["params"],"Size_MB":f"{v['mb']:.3f}",
                 "Inference_ms":f"{v['inf']:.0f}±{v['inf_s']:.0f}",
                 "Per_sample_us":f"{v['us']:.1f}",
                 "TrainStep_ms":f"{v['tr']:.0f}±{v['tr_s']:.0f}",
                 "SeqLen_T":v["T"],"Architecture":v["arch"],"Input":v["input"]})
df_out=pd.DataFrame(rows)
df_out.to_csv(OUT_CSV,index=False)
print(f"\nCSV saved: {OUT_CSV}")

# ── VISUALIZATION ─────────────────────────────────────────────────────
COLORS = {
    "STT (no node emb)": "#4C72B0",
    "AGG-DGRU Optuna":   "#DD8452",
    "STGCN":             "#55A868",
    "GAT":               "#C44E52",
}
names   = list(models_info.keys())
colors  = [COLORS[n] for n in names]
params_ = [models_info[n]["params"]/1e3  for n in names]
mb_     = [models_info[n]["mb"]          for n in names]
inf_m   = [models_info[n]["inf"]         for n in names]
inf_s_  = [models_info[n]["inf_s"]       for n in names]
tr_m    = [models_info[n]["tr"]          for n in names]
tr_s_   = [models_info[n]["tr_s"]        for n in names]
us_     = [models_info[n]["us"]          for n in names]

short = ["STT\n(no emb)", "AGG-DGRU\nOptuna", "STGCN", "GAT"]

fig = plt.figure(figsize=(20, 14))
fig.suptitle(f"Model Complexity Comparison  (M={M}, N={N:,}, CPU benchmark)",
             fontsize=14, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
axes = [fig.add_subplot(gs[r,c]) for r in range(2) for c in range(3)]

def bar_panel(ax, vals, errs, title, ylabel, annotate_fmt="{:.0f}", color_list=colors):
    x=np.arange(len(names))
    bars=ax.bar(x, vals, yerr=errs if errs else None, capsize=4,
                color=color_list, edgecolor="white", width=0.6)
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.03,
                annotate_fmt.format(v), ha="center", fontsize=9, fontweight="bold")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8)
    ax.set_ylim(0, max(vals)*1.25 if max(vals)>0 else 1)
    ax.grid(axis="y", alpha=0.3, linestyle=":")

# (0,0) Parameters
bar_panel(axes[0], params_, None, "Parameter Count", "Parameters (K)", "{:.1f}K")

# (0,1) Model size MB
bar_panel(axes[1], mb_, None, "Model Size (fp32)", "MB", "{:.3f}")

# (0,2) Inference time
bar_panel(axes[2], inf_m, inf_s_, "Inference Time (full dataset)", "ms", "{:.0f}ms")

# (1,0) Per-sample latency
bar_panel(axes[3], us_, None, "Per-Sample Latency", "µs / sample", "{:.1f}µs")

# (1,1) Training step time
bar_panel(axes[4], tr_m, tr_s_, "Training Step (fwd+bwd) Time", "ms / epoch", "{:.0f}ms")

# (1,2) Summary table
ax = axes[5]; ax.axis("off")
col_labels = ["Model", "Params", "Size", "Inference", "Per-sample", "Train/ep", "T", "Arch"]
cell_data = []
for n in names:
    v=models_info[n]
    cell_data.append([
        n,
        f"{v['params']/1e3:.1f}K",
        f"{v['mb']:.3f}MB",
        f"{v['inf']:.0f}±{v['inf_s']:.0f}ms",
        f"{v['us']:.1f}µs",
        f"{v['tr']:.0f}±{v['tr_s']:.0f}ms",
        str(v['T']),
        v['arch'][:20],
    ])
tbl=ax.table(cellText=cell_data, colLabels=col_labels, loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(7.5); tbl.scale(1.0, 1.8)
for (r,c),cell in tbl.get_celld().items():
    if r==0:
        cell.set_facecolor("#2c3e50"); cell.set_text_props(color="white",fontweight="bold")
    elif r>0 and c==0:
        cell.set_facecolor(list(COLORS.values())[r-1]+"33")
    cell.set_edgecolor("#dddddd")
ax.set_title("Summary Table", fontsize=10, fontweight="bold")

# Color legend
handles=[plt.Rectangle((0,0),1,1,color=COLORS[n],label=n) for n in names]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
           bbox_to_anchor=(0.5,-0.01), framealpha=0.9)

plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
print(f"Figure saved: {OUT_PNG}")
