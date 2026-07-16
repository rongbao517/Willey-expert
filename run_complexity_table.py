"""
Model Complexity Comparison Table
Computes for both STTransformer and AGG-DGRU:
  - Parameter count (total / by component)
  - FLOPs (MACs×2, manual estimation)
  - Inference time (mean ± std, ms)
  - Training step time (estimate per epoch, ms)
  - Peak activation memory (MB)
Outputs: console table + complexity_comparison.png + complexity_table.csv
"""
import os, ast, random, time, gc
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

CSV_PATH = "/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv"
SAVE_DIR = "/home/b5by/zhirong.b5by/work/willey revise/STTransformer-Binary-output"
DEVICE = "cpu"; RANDOM_SEED = 42
LABEL_MAP = {0:0,1:1,2:1}; FIXED_LEN=48; K_NEIGHBORS=8
LAT_COL="Latitude"; LON_COL_CANDS=["Longtitude","Longitude"]
GRID_COL="Grid ID"; MONTH_COL="month"; LABEL_COL="label"
SEQ_TC="Traffic Congestion"; SEQ_DM="Demand"; BIN_LABEL="_binary_label"
os.makedirs(SAVE_DIR, exist_ok=True)

# ── data helpers ───────────────────────────────────────────────────────
def parse_list(v):
    if isinstance(v,(list,np.ndarray)): return list(v)
    try: return ast.literal_eval(str(v))
    except: return []

def to_seq(v,L=FIXED_LEN):
    v=[float(x) for x in parse_list(v)]
    return np.asarray((v[:L] if len(v)>=L else v+[0.]*(L-len(v))),dtype=np.float32)

def resolve_lon(df):
    for c in LON_COL_CANDS:
        if c in df.columns: return c
    raise ValueError

def load_data():
    df=pd.read_csv(CSV_PATH); df.columns=[str(c).strip() for c in df.columns]
    lon=resolve_lon(df)
    df[BIN_LABEL]=df[LABEL_COL].map(LABEL_MAP)
    df=df.dropna(subset=[BIN_LABEL,SEQ_TC,SEQ_DM]).copy().reset_index(drop=True)
    df[BIN_LABEL]=df[BIN_LABEL].astype(int)
    df=df.drop_duplicates([GRID_COL,MONTH_COL],keep="first").reset_index(drop=True)

    months=sorted(df[MONTH_COL].unique()); M=len(months)
    n_t=max(1,int(np.ceil(M*0.2))); n_v=max(1,int(np.ceil(M*0.2)))
    tm=set(months[-n_t:]); vm=set(months[-(n_t+n_v):-n_t]); trm=set(months[:-(n_t+n_v)])
    tri=df.index[df[MONTH_COL].isin(trm)].to_numpy()

    sc_cols=[c for c in [LAT_COL,lon,"Area Type","Dist_km","Avg_House_Price",
             "month_sin","month_cos","Avg_Temp","Avg_Wind_km_h","Avg_Humidity_%",
             "Avg_Visibility_km","Avg_Cloud_%","Avg_Shortwave_W_m2"] if c in df.columns]
    sr=(df[sc_cols].apply(pd.to_numeric,errors="coerce")
        .replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32))
    sr=StandardScaler().fit(sr[tri]).transform(sr).astype(np.float32)

    tc=np.stack([to_seq(x) for x in df[SEQ_TC]])
    dm=np.stack([to_seq(x) for x in df[SEQ_DM]])
    tc=StandardScaler().fit(tc[tri].reshape(-1,1)).transform(tc.reshape(-1,1)).reshape(tc.shape).astype(np.float32)
    dm=StandardScaler().fit(dm[tri].reshape(-1,1)).transform(dm.reshape(-1,1)).reshape(dm.shape).astype(np.float32)

    gi=(df[[GRID_COL,LAT_COL,lon]].drop_duplicates(GRID_COL)
        .sort_values(GRID_COL).reset_index(drop=True))
    gids=gi[GRID_COL].tolist(); g2i={g:i for i,g in enumerate(gids)}
    mons=months; m2i={m:i for i,m in enumerate(mons)}

    N=len(gids); Mv=len(mons); D=sr.shape[1]
    Xd=np.zeros((Mv,N,FIXED_LEN,2),dtype=np.float32)
    Xs=np.zeros((Mv,N,D),dtype=np.float32)
    for ri,row in df.iterrows():
        mi=m2i[row[MONTH_COL]]; ni=g2i[row[GRID_COL]]
        Xd[mi,ni,:,0]=tc[ri]; Xd[mi,ni,:,1]=dm[ri]; Xs[mi,ni]=sr[ri]

    coords=(gi[[LAT_COL,lon]].apply(pd.to_numeric,errors="coerce").fillna(0.).values)
    A=np.zeros((N,N),dtype=np.float32)
    nbrs=NearestNeighbors(n_neighbors=min(K_NEIGHBORS+1,N),metric="euclidean").fit(coords)
    _,neigh=nbrs.kneighbors(coords)
    for i,ns in enumerate(neigh):
        for j in ns[1:]:
            if i!=int(j): A[i,int(j)]=1.; A[int(j),i]=1.

    nl=[]
    for i in range(N):
        ns=np.where(A[i]>0)[0].astype(int).tolist()
        nl.append([i]+[j for j in ns if j!=i])
    md=max(len(x) for x in nl)
    nb_idx=np.full((N,md),-1,dtype=np.int64)
    for i,ns in enumerate(nl): nb_idx[i,:len(ns)]=ns
    nb_t=torch.tensor(nb_idx,dtype=torch.long)
    K_avg=float((nb_t>=0).float().sum(1).mean().item())

    return (torch.tensor(Xd), torch.tensor(Xs), nb_t, Mv, N, FIXED_LEN, D, K_avg)

# ── Model 1: STTransformer ─────────────────────────────────────────────
class LocalSpatialAttn(nn.Module):
    def __init__(self,d,nh,dr=0.):
        super().__init__()
        self.nh=nh; self.hd=d//nh; self.sc=self.hd**-.5
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d)
        self.v=nn.Linear(d,d); self.o=nn.Linear(d,d)
        self.dp=nn.Dropout(dr); self.d=d
    def forward(self,x,ni):
        B,N,D=x.shape; K=ni.shape[1]
        q=self.q(x).view(B,N,self.nh,self.hd); k=self.k(x).view(B,N,self.nh,self.hd); v=self.v(x).view(B,N,self.nh,self.hd)
        si=ni.clamp(0); kn=k[:,si]; vn=v[:,si]
        sc=(q.unsqueeze(2)*kn).sum(-1)*self.sc
        sc=sc.masked_fill(~(ni>=0).view(1,N,K,1),-1e9)
        a=torch.softmax(sc,2); a=self.dp(a)
        return self.o((a.unsqueeze(-1)*vn).sum(2).reshape(B,N,D))

class SpatialBlock_ST(nn.Module):
    def __init__(self,d,nh,ff,dr):
        super().__init__()
        self.n1=nn.LayerNorm(d); self.at=LocalSpatialAttn(d,nh,dr); self.d1=nn.Dropout(dr)
        self.n2=nn.LayerNorm(d); self.ff=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(dr),nn.Linear(ff,d)); self.d2=nn.Dropout(dr)
    def forward(self,x,ni): x=x+self.d1(self.at(self.n1(x),ni)); return x+self.d2(self.ff(self.n2(x)))

class STTransformer(nn.Module):
    def __init__(self,N,dc=2,ds=13,L=48,d=64,nh=4,ntl=1,nsl=2,ff=128,dr=0.,nc=2):
        super().__init__()
        self.d=d; self.L=L; self.N=N
        self.dp_=nn.Linear(dc,d); self.sp_=nn.Linear(ds,d)
        self.te=nn.Parameter(torch.randn(1,1,L,d)*.02)
        self.ne=nn.Parameter(torch.randn(1,N,1,d)*.02)
        self.in_=nn.LayerNorm(d)
        enc=nn.TransformerEncoderLayer(d,nh,ff,dr,batch_first=True,norm_first=True,activation="gelu")
        self.tenc=nn.TransformerEncoder(enc,ntl)
        self.sblk=nn.ModuleList([SpatialBlock_ST(d,nh,ff,dr) for _ in range(nsl)])
        self.cls=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Dropout(dr),nn.Linear(d,nc))
    def forward(self,xd,xs,ni):
        B,N,T,C=xd.shape
        x=self.dp_(xd)+self.sp_(xs).unsqueeze(2)+self.te[:,:,:T,:]+self.ne[:,:N,:,:]
        x=self.in_(x).reshape(B*N,T,self.d)
        x=self.tenc(x)
        nr=x.mean(1).reshape(B,N,self.d)
        for b in self.sblk: nr=b(nr,ni)
        return self.cls(nr)

# ── Model 2: AGG-DGRU ──────────────────────────────────────────────────
class TemporalAttnPool(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.sc=nn.Sequential(nn.Linear(h,h),nn.Tanh(),nn.Linear(h,1))
    def forward(self,x):
        w=torch.softmax(self.sc(x).squeeze(-1),1)
        return (x*w.unsqueeze(-1)).sum(1),w

class GatedSpatialBlock(nn.Module):
    def __init__(self,d,nh,ff,dr):
        super().__init__()
        self.n1=nn.LayerNorm(d); self.at=LocalSpatialAttn(d,nh,dr)
        self.gate=nn.Sequential(nn.Linear(d*2,d),nn.Sigmoid()); self.d1=nn.Dropout(dr)
        self.n2=nn.LayerNorm(d); self.ff=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(dr),nn.Linear(ff,d)); self.d2=nn.Dropout(dr)
    def forward(self,x,ni):
        sp=self.at(self.n1(x),ni)
        g=self.gate(torch.cat([x,sp],-1))
        x=x+self.d1(g*sp)
        return x+self.d2(self.ff(self.n2(x)))

class AGG_DGRU(nn.Module):
    def __init__(self,N,ds=13,rnn="gru",h=64,nl=1,bi=False,d=64,nh=4,nsl=2,ff=128,dr=0.,nc=2):
        super().__init__()
        RNN=nn.LSTM if rnn=="lstm" else nn.GRU
        self.rd=h*(2 if bi else 1)
        self.rtc=RNN(1,h,num_layers=nl,batch_first=True,bidirectional=bi,dropout=dr if nl>1 else 0.)
        self.rdm=RNN(1,h,num_layers=nl,batch_first=True,bidirectional=bi,dropout=dr if nl>1 else 0.)
        self.ptc=TemporalAttnPool(self.rd); self.pdm=TemporalAttnPool(self.rd)
        self.se=nn.Sequential(nn.LayerNorm(ds),nn.Linear(ds,self.rd),nn.GELU(),nn.Dropout(dr))
        self.cg=nn.Sequential(nn.Linear(self.rd*3,self.rd),nn.Sigmoid())
        self.fp=nn.Sequential(nn.LayerNorm(self.rd*2),nn.Linear(self.rd*2,d),nn.GELU(),nn.Dropout(dr))
        self.sblk=nn.ModuleList([GatedSpatialBlock(d,nh,ff,dr) for _ in range(nsl)])
        self.cls=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Dropout(dr),nn.Linear(d,nc))
    def forward(self,xd,xs,ni):
        B,N,T,C=xd.shape; BN=B*N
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

# ── FLOPs estimators ───────────────────────────────────────────────────
def flops_stt(M,N,T,D,d=64,nh=4,ff=128,ntl=1,nsl=2,K=9):
    f={}
    f["dyn_proj"]    = 2*M*N*T*2*d
    f["static_proj"] = 2*M*N*D*d
    f["temp_QKV"]    = 2*M*N*ntl*T*d*d*3
    f["temp_attn"]   = 2*M*N*ntl*nh*T*T*(d//nh)*2   # score + wsum
    f["temp_out"]    = 2*M*N*ntl*T*d*d
    f["temp_ffn"]    = 2*M*N*ntl*T*(d*ff+ff*d)
    f["spat_QKV"]    = 2*M*N*nsl*d*d*3
    f["spat_attn"]   = 2*M*N*nsl*K*nh*(d//nh)*2
    f["spat_out"]    = 2*M*N*nsl*d*d
    f["spat_ffn"]    = 2*M*N*nsl*(d*ff+ff*d)
    f["classifier"]  = 2*M*N*(d*d+d*2)
    return f

def flops_gru(M,N,T,D,h=64,d=64,nh=4,ff=128,nsl=2,K=9):
    f={}
    rd=h
    # GRU: 3 gates, each (input+hidden)→hidden: 2 GRUs × T steps × (input=1, hidden=h)
    gru_per_step = 2*(1+h)*h*3 + (1+h)*h  # 3 gate mats (with output gate) approx 4*(1+h)*h
    gru_per_step = 4*(1+rd)*rd             # rough GRU total per step
    f["rnn_tc"]      = 2*M*N*T*gru_per_step
    f["rnn_dm"]      = 2*M*N*T*gru_per_step
    f["attn_pool_tc"]= 2*M*N*(T*rd*rd+T*rd)   # two linears in score
    f["attn_pool_dm"]= 2*M*N*(T*rd*rd+T*rd)
    f["static_enc"]  = 2*M*N*D*rd
    f["cross_gate"]  = 2*M*N*rd*3*rd
    f["fusion_proj"] = 2*M*N*rd*2*d
    f["spat_QKV"]    = 2*M*N*nsl*d*d*3
    f["spat_attn"]   = 2*M*N*nsl*K*nh*(d//nh)*2
    f["spat_gate"]   = 2*M*N*nsl*d*2*d   # gate linear
    f["spat_out"]    = 2*M*N*nsl*d*d
    f["spat_ffn"]    = 2*M*N*nsl*(d*ff+ff*d)
    f["classifier"]  = 2*M*N*(d*d+d*2)
    return f

# ── Timing utilities ───────────────────────────────────────────────────
def count_params(model):
    total=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb=sum(p.element_size()*p.numel() for p in model.parameters())/1024**2
    return total, trainable, size_mb

def time_inference(model, Xd, Xs, nb, warmup=3, repeats=8):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup): model(Xd,Xs,nb)
        ts=[]
        for _ in range(repeats):
            t0=time.perf_counter(); model(Xd,Xs,nb); ts.append((time.perf_counter()-t0)*1000)
    return np.mean(ts), np.std(ts), np.min(ts)

def time_train_step(model, Xd, Xs, nb, y, mask, repeats=3):
    """Time a single forward+backward pass (one epoch)."""
    from torch.nn import CrossEntropyLoss
    crit=CrossEntropyLoss()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    model.train()
    ts=[]
    for _ in range(repeats):
        opt.zero_grad()
        t0=time.perf_counter()
        logits=model(Xd,Xs,nb)
        loss=crit(logits[mask],y[mask])
        loss.backward()
        opt.step()
        ts.append((time.perf_counter()-t0)*1000)
    return np.mean(ts), np.std(ts)

def activation_mem_mb(M,N,T,d,h=None):
    """Rough peak activation memory (MB) during forward."""
    # Key large tensors that coexist
    if h is None:  # STTransformer
        dyn_emb   = M*N*T*d*4/1024**2          # [M,N,T,d]
        temp_input= M*N*T*d*4/1024**2          # reshaped before tenc
        temp_out  = M*N*T*d*4/1024**2
        node_repr = M*N*d*4/1024**2
        return dyn_emb + temp_input + temp_out + node_repr
    else:          # AGG-DGRU
        rnn_out   = 2*M*N*T*h*4/1024**2        # 2 GRUs × T hidden states
        pooled    = 2*M*N*h*4/1024**2
        fused     = M*N*d*4/1024**2
        return rnn_out + pooled + fused

# ── MAIN ───────────────────────────────────────────────────────────────
random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED); torch.manual_seed(RANDOM_SEED)

print("Loading data …")
Xd, Xs, nb, M, N, T, D, K_avg = load_data()
print(f"  M={M}, N={N}, T={T}, D={D}, K_avg={K_avg:.1f}")

# Dummy labels/mask for training step timing
y_dummy   = torch.randint(0, 2, (M, N))
mask_all  = torch.ones(M, N, dtype=torch.bool)

print("\nInstantiating models …")
stt  = STTransformer(N, dc=2, ds=D, L=T, d=64, nh=4, ntl=1, nsl=2, ff=128, dr=0.)
gru  = AGG_DGRU    (N, ds=D, rnn="gru", h=64, nl=1, bi=False, d=64, nh=4, nsl=2, ff=128, dr=0.)

# ── Parameters ──────────────────────────────────────────────────────
stt_total, stt_train, stt_mb = count_params(stt)
gru_total, gru_train, gru_mb = count_params(gru)

# ── FLOPs ──────────────────────────────────────────────────────────
K=int(K_avg)
stt_f = flops_stt(M,N,T,D,d=64,nh=4,ff=128,ntl=1,nsl=2,K=K)
gru_f = flops_gru(M,N,T,D,h=64,d=64,nh=4,ff=128,nsl=2,K=K)
stt_gflops = sum(stt_f.values())/1e9
gru_gflops = sum(gru_f.values())/1e9

# ── Inference time ──────────────────────────────────────────────────
print("Timing STTransformer inference …")
stt_inf_mean, stt_inf_std, stt_inf_min = time_inference(stt, Xd, Xs, nb)
print(f"  STT: {stt_inf_mean:.0f} ± {stt_inf_std:.0f} ms")
print("Timing AGG-DGRU inference …")
gru_inf_mean, gru_inf_std, gru_inf_min = time_inference(gru, Xd, Xs, nb)
print(f"  GRU: {gru_inf_mean:.0f} ± {gru_inf_std:.0f} ms")

# ── Training step time ──────────────────────────────────────────────
print("Timing STTransformer training step (fwd+bwd) …")
stt_tr_mean, stt_tr_std = time_train_step(stt, Xd, Xs, nb, y_dummy, mask_all, repeats=3)
print(f"  STT: {stt_tr_mean:.0f} ± {stt_tr_std:.0f} ms / epoch")
print("Timing AGG-DGRU training step (fwd+bwd) …")
gru_tr_mean, gru_tr_std = time_train_step(gru, Xd, Xs, nb, y_dummy, mask_all, repeats=3)
print(f"  GRU: {gru_tr_mean:.0f} ± {gru_tr_std:.0f} ms / epoch")

# ── Activation memory ───────────────────────────────────────────────
stt_act = activation_mem_mb(M,N,T,d=64)
gru_act = activation_mem_mb(M,N,T,d=64,h=64)
samples  = M*N

# ── Per-sample latency (µs) ─────────────────────────────────────────
stt_per_us = stt_inf_mean/samples*1000
gru_per_us = gru_inf_mean/samples*1000

# ── Print summary table ─────────────────────────────────────────────
print("\n" + "="*72)
print(f"{'Metric':<35} {'STTransformer':>16} {'AGG-DGRU':>16}")
print("="*72)
rows_data = [
    ("Total parameters",      f"{stt_total:,}",  f"{gru_total:,}"),
    ("Trainable parameters",  f"{stt_train:,}",  f"{gru_train:,}"),
    ("Model size (fp32, MB)", f"{stt_mb:.4f}",   f"{gru_mb:.4f}"),
    ("───────────────────────────────────────────────────────────────────", "", ""),
    ("Total FLOPs (GFLOPs)",  f"{stt_gflops:.2f}", f"{gru_gflops:.2f}"),
    ("  Temporal module",
     f"{(stt_f['temp_QKV']+stt_f['temp_attn']+stt_f['temp_out']+stt_f['temp_ffn'])/1e9:.2f} G",
     f"{(gru_f['rnn_tc']+gru_f['rnn_dm']+gru_f['attn_pool_tc']+gru_f['attn_pool_dm'])/1e9:.2f} G"),
    ("  Spatial module",
     f"{(stt_f['spat_QKV']+stt_f['spat_attn']+stt_f['spat_out']+stt_f['spat_ffn'])/1e9:.2f} G",
     f"{(gru_f['spat_QKV']+gru_f['spat_attn']+gru_f['spat_gate']+gru_f['spat_out']+gru_f['spat_ffn'])/1e9:.2f} G"),
    ("───────────────────────────────────────────────────────────────────", "", ""),
    ("Inference time (ms)",   f"{stt_inf_mean:.0f}±{stt_inf_std:.0f}", f"{gru_inf_mean:.0f}±{gru_inf_std:.0f}"),
    ("Per-sample latency (µs)",f"{stt_per_us:.1f}", f"{gru_per_us:.1f}"),
    ("Train step time (ms/epoch)", f"{stt_tr_mean:.0f}±{stt_tr_std:.0f}", f"{gru_tr_mean:.0f}±{gru_tr_std:.0f}"),
    ("───────────────────────────────────────────────────────────────────", "", ""),
    ("Peak activation mem (MB)", f"{stt_act:.1f}", f"{gru_act:.1f}"),
    ("Total memory (act+param, MB)", f"{stt_act+stt_mb:.1f}", f"{gru_act+gru_mb:.1f}"),
    ("───────────────────────────────────────────────────────────────────", "", ""),
    ("Batch shape (M×N)",     f"{M}×{N}={M*N:,}", f"{M}×{N}={M*N:,}"),
    ("Seq length T",          f"{T}", f"{T}"),
    ("d_model / heads",       "64 / 4", "64 / 4"),
    ("Temporal model",        "Transformer", "GRU + AttnPool"),
    ("Spatial model",         "LocalAttn", "Gated LocalAttn"),
]
for m, a, b in rows_data:
    if m.startswith("─"):
        print("-"*72)
    else:
        print(f"  {m:<33} {a:>16} {b:>16}")
print("="*72)

# ── Save CSV ─────────────────────────────────────────────────────────
csv_rows = [r for r in rows_data if not r[0].startswith("─")]
df_out = pd.DataFrame(csv_rows, columns=["Metric","STTransformer","AGG-DGRU"])
csv_path = str(Path(SAVE_DIR)/"complexity_table.csv")
df_out.to_csv(csv_path, index=False)
print(f"\nCSV saved: {csv_path}")

# ── Visualization (4 panels) ─────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle("Model Complexity Comparison: STTransformer vs AGG-DGRU\n"
             f"(Full dataset: M={M}, N={N:,}, T={T}, CPU benchmark)", fontsize=13, fontweight="bold")

COLORS = {"STTransformer": "#4C72B0", "AGG-DGRU": "#DD8452"}
models = ["STTransformer", "AGG-DGRU"]
x = np.arange(len(models))

# (a) Parameters
ax = axes[0, 0]
params_vals = [stt_total/1e3, gru_total/1e3]
bars = ax.bar(models, params_vals, color=[COLORS[m] for m in models], width=0.5, edgecolor="white")
for bar, v in zip(bars, params_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.02,
            f"{v:.1f}K", ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("Parameters (K)")
ax.set_title("Parameter Count")
ax.set_ylim(0, max(params_vals)*1.25)

# (b) FLOPs breakdown (stacked bar)
ax = axes[0, 1]
stt_comp = {"Temporal": (stt_f['temp_QKV']+stt_f['temp_attn']+stt_f['temp_out']+stt_f['temp_ffn'])/1e9,
            "Spatial":  (stt_f['spat_QKV']+stt_f['spat_attn']+stt_f['spat_out']+stt_f['spat_ffn'])/1e9,
            "Other":    (stt_f['dyn_proj']+stt_f['static_proj']+stt_f['classifier'])/1e9}
gru_comp = {"Temporal": (gru_f['rnn_tc']+gru_f['rnn_dm']+gru_f['attn_pool_tc']+gru_f['attn_pool_dm'])/1e9,
            "Spatial":  (gru_f['spat_QKV']+gru_f['spat_attn']+gru_f['spat_gate']+gru_f['spat_out']+gru_f['spat_ffn'])/1e9,
            "Other":    (gru_f['static_enc']+gru_f['cross_gate']+gru_f['fusion_proj']+gru_f['classifier'])/1e9}
comp_colors = {"Temporal":"#4878CF","Spatial":"#6ACC65","Other":"#D65F5F"}
bottoms = [0, 0]
for comp_name, clr in comp_colors.items():
    vals = [stt_comp[comp_name], gru_comp[comp_name]]
    ax.bar(models, vals, bottom=bottoms, color=clr, label=comp_name, width=0.5, edgecolor="white")
    for i, (v, b) in enumerate(zip(vals, bottoms)):
        if v > 0.5:
            ax.text(i, b+v/2, f"{v:.1f}G", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    bottoms = [bottoms[i]+vals[i] for i in range(2)]
ax.set_ylabel("GFLOPs")
ax.set_title(f"FLOPs Breakdown\n(STT: {stt_gflops:.1f}G  vs  GRU: {gru_gflops:.1f}G)")
ax.legend(loc="upper right", fontsize=9)

# (c) Time comparison
ax = axes[1, 0]
time_data = {
    "Inference\n(ms)": [stt_inf_mean, gru_inf_mean],
    "Train step\n(ms/epoch)": [stt_tr_mean, gru_tr_mean],
}
errs = {
    "Inference\n(ms)": [stt_inf_std, gru_inf_std],
    "Train step\n(ms/epoch)": [stt_tr_std, gru_tr_std],
}
n_groups=len(time_data); bw=0.35; xi=np.arange(n_groups)
for mi, (model_name, clr) in enumerate(COLORS.items()):
    vals=[list(time_data.values())[gi][mi] for gi in range(n_groups)]
    erv=[list(errs.values())[gi][mi] for gi in range(n_groups)]
    bars2=ax.bar(xi+mi*bw, vals, bw, label=model_name, color=clr, yerr=erv, capsize=4, edgecolor="white")
    for bar,v in zip(bars2,vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(erv)*0.3,
                f"{v:.0f}", ha="center", fontsize=9)
ax.set_xticks(xi+bw/2); ax.set_xticklabels(list(time_data.keys()))
ax.set_ylabel("Time (ms)")
ax.set_title("Inference & Training Step Time\n(CPU, mean ± std)")
ax.legend(fontsize=9)

# (d) Summary table
ax = axes[1, 1]
ax.axis("off")
table_rows = [
    ["",                      "STTransformer",    "AGG-DGRU"],
    ["Parameters",            f"{stt_total/1e3:.1f}K",  f"{gru_total/1e3:.1f}K"],
    ["Model size",            f"{stt_mb:.3f} MB", f"{gru_mb:.3f} MB"],
    ["FLOPs",                 f"{stt_gflops:.2f} G",   f"{gru_gflops:.2f} G"],
    ["  — Temporal",          f"{stt_comp['Temporal']:.1f} G ({stt_comp['Temporal']/stt_gflops*100:.0f}%)",
                               f"{gru_comp['Temporal']:.1f} G ({gru_comp['Temporal']/gru_gflops*100:.0f}%)"],
    ["  — Spatial",           f"{stt_comp['Spatial']:.2f} G ({stt_comp['Spatial']/stt_gflops*100:.0f}%)",
                               f"{gru_comp['Spatial']:.2f} G ({gru_comp['Spatial']/gru_gflops*100:.0f}%)"],
    ["Inference time",        f"{stt_inf_mean:.0f}±{stt_inf_std:.0f} ms", f"{gru_inf_mean:.0f}±{gru_inf_std:.0f} ms"],
    ["Per-sample",            f"{stt_per_us:.1f} µs",   f"{gru_per_us:.1f} µs"],
    ["Train/epoch",           f"{stt_tr_mean:.0f}±{stt_tr_std:.0f} ms", f"{gru_tr_mean:.0f}±{gru_tr_std:.0f} ms"],
    ["Activation memory",     f"{stt_act:.0f} MB",      f"{gru_act:.0f} MB"],
    ["Temporal arch",         "Self-Attention",          "GRU+AttnPool"],
    ["Spatial arch",          "Local MHA",               "Gated Local MHA"],
]
tbl=ax.table(cellText=table_rows[1:], colLabels=table_rows[0], loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1.0, 1.6)
# Highlight header
for (r,c),cell in tbl.get_celld().items():
    if r==0: cell.set_facecolor("#4C72B0" if c==1 else "#DD8452" if c==2 else "#E0E0E0"); cell.set_text_props(color="white" if c>0 else "black",fontweight="bold")
ax.set_title("Complexity Summary Table")

plt.tight_layout()
out_png = str(Path(SAVE_DIR)/"complexity_comparison.png")
plt.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"Figure saved: {out_png}")

# ── Print key conclusions ─────────────────────────────────────────────
print("\n" + "="*72)
print("KEY CONCLUSIONS")
print("="*72)
param_ratio = gru_total/stt_total
flop_ratio  = gru_gflops/stt_gflops
inf_ratio   = gru_inf_mean/stt_inf_mean
tr_ratio    = gru_tr_mean/stt_tr_mean
print(f"  AGG-DGRU has {param_ratio:.1f}× {'more' if param_ratio>1 else 'fewer'} parameters than STTransformer")
print(f"  AGG-DGRU has {flop_ratio:.1f}× {'more' if flop_ratio>1 else 'fewer'} FLOPs than STTransformer")
print(f"  AGG-DGRU is {inf_ratio:.1f}× {'slower' if inf_ratio>1 else 'faster'} at inference")
print(f"  AGG-DGRU training step is {tr_ratio:.1f}× {'slower' if tr_ratio>1 else 'faster'}")
print(f"  STTransformer dominates FLOPs in temporal module ({stt_comp['Temporal']/stt_gflops*100:.0f}% = O(T²) attention)")
print(f"  AGG-DGRU temporal module is O(T) via GRU, FLOPs = {gru_comp['Temporal']/gru_gflops*100:.0f}% of total")
print(f"  Spatial FLOPs are small in both models ({stt_comp['Spatial']/stt_gflops*100:.0f}% / {gru_comp['Spatial']/gru_gflops*100:.0f}%) — KNN local attention is efficient")
