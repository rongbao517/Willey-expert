"""
STTransformer Binary Classification — Deep Learning Model Profiling
Metrics covered:
  1. Inference latency (mean ± std, warm-up excluded)
  2. Throughput (grid-months / second)
  3. Per-module forward-time breakdown (hook-based)
  4. FLOPs estimation (manual, architecture-aware)
  5. CPU memory delta during forward pass
  6. Parameter distribution across components
  7. Summary visualization (4 panels)
"""
import os, ast, time, random, gc
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# ── paths ──────────────────────────────────────────────────────────────
CSV_PATH = "/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv"
SAVE_DIR = "/home/b5by/zhirong.b5by/work/willey revise/STTransformer-Binary-output"
DEVICE   = "cpu"
RANDOM_SEED = 42
LABEL_MAP   = {0: 0, 1: 1, 2: 1}
SPLIT_MODE  = "time"
TEST_SIZE   = 0.2; VAL_SIZE = 0.2
FIXED_LEN   = 48;  K_NEIGHBORS = 8
USE_GRID_ID_AS_FEATURE = False
LAT_COL = "Latitude"; LON_COL_CANDIDATES = ["Longtitude", "Longitude"]
GRID_COL = "Grid ID"; MONTH_COL = "month"; LABEL_COL = "label"
SEQ_COL_TC = "Traffic Congestion"; SEQ_COL_DM = "Demand"
BINARY_LABEL_COL = "_binary_label"
os.makedirs(SAVE_DIR, exist_ok=True)

# ── helpers ────────────────────────────────────────────────────────────
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def parse_list_like(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try: return ast.literal_eval(str(v))
    except: return []

def to_fixed_len(v, L=FIXED_LEN):
    v = [float(x) for x in parse_list_like(v)]
    return np.asarray((v[:L] if len(v)>=L else v+[0.]*(L-len(v))), dtype=np.float32)

def resolve_lon(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: return c
    raise ValueError("Longitude column not found")

def load_df(path):
    df = pd.read_csv(path); df.columns = [str(c).strip() for c in df.columns]
    lon = resolve_lon(df)
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)
    dup = df.duplicated([GRID_COL, MONTH_COL]).sum()
    if dup: df = df.drop_duplicates([GRID_COL, MONTH_COL], keep="first").reset_index(drop=True)
    return df

def get_static_cols(df):
    lon = resolve_lon(df)
    cands = [LAT_COL, lon, "Area Type", "Dist_km", "Avg_House_Price",
             "month_sin", "month_cos", "Avg_Temp", "Avg_Wind_km_h",
             "Avg_Humidity_%", "Avg_Visibility_km", "Avg_Cloud_%", "Avg_Shortwave_W_m2"]
    return [c for c in cands if c in df.columns]

def time_split(df, labels):
    months = sorted(df[MONTH_COL].dropna().unique().tolist())
    n_t = max(1, int(np.ceil(len(months)*TEST_SIZE)))
    n_v = max(1, int(np.ceil(len(months)*VAL_SIZE)))
    tm = set(months[-n_t:]); vm = set(months[-(n_t+n_v):-n_t]); trm = set(months[:-(n_t+n_v)])
    return (df.index[df[MONTH_COL].isin(trm)].to_numpy(),
            df.index[df[MONTH_COL].isin(vm)].to_numpy(),
            df.index[df[MONTH_COL].isin(tm)].to_numpy())

def build_adj(grid_info, lon_col, k):
    N = len(grid_info); A = np.zeros((N, N), dtype=np.float32)
    coords = grid_info[[LAT_COL, lon_col]].apply(pd.to_numeric, errors="coerce").fillna(0.).values
    nbrs = NearestNeighbors(n_neighbors=min(k+1,N), metric="euclidean").fit(coords)
    _, neigh = nbrs.kneighbors(coords)
    for i, ns in enumerate(neigh):
        for j in ns[1:]:
            if i != int(j): A[i,int(j)] = 1.; A[int(j),i] = 1.
    return A

def norm_adj(A):
    A = A.astype(np.float32); At = A + np.eye(A.shape[0], dtype=np.float32)
    d = At.sum(1); inv = 1./np.sqrt(np.maximum(d,1e-12))
    return (inv[:,None]*At*inv[None,:]).astype(np.float32)

def build_nbr(A):
    N = A.shape[0]; nl = []
    for i in range(N):
        ns = np.where(A[i]>0)[0].astype(int).tolist()
        nl.append([i]+[j for j in ns if j!=i])
    md = max(len(x) for x in nl)
    idx = np.full((N, md), -1, dtype=np.int64)
    for i, ns in enumerate(nl): idx[i,:len(ns)] = ns
    return torch.tensor(idx, dtype=torch.long)

# ── model ──────────────────────────────────────────────────────────────
class LocalSpatialAttention(nn.Module):
    def __init__(self, d, nh, dr=0.):
        super().__init__()
        self.nh = nh; self.hd = d//nh; self.sc = self.hd**-.5
        self.q = nn.Linear(d,d); self.k = nn.Linear(d,d)
        self.v = nn.Linear(d,d); self.o = nn.Linear(d,d)
        self.dp = nn.Dropout(dr); self.d = d

    def forward(self, x, ni):
        B,N,D = x.shape; K = ni.shape[1]
        q = self.q(x).view(B,N,self.nh,self.hd)
        k = self.k(x).view(B,N,self.nh,self.hd)
        v = self.v(x).view(B,N,self.nh,self.hd)
        vm = ni>=0; si = ni.clamp(0)
        kn = k[:,si]; vn = v[:,si]
        sc = (q.unsqueeze(2)*kn).sum(-1)*self.sc
        sc = sc.masked_fill(~vm.view(1,N,K,1),-1e9)
        a  = torch.softmax(sc,2); a = self.dp(a)
        o  = (a.unsqueeze(-1)*vn).sum(2).reshape(B,N,D)
        return self.o(o)

class SpatialBlock(nn.Module):
    def __init__(self, d, nh, ff=128, dr=0.):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.at = LocalSpatialAttention(d,nh,dr); self.d1 = nn.Dropout(dr)
        self.n2 = nn.LayerNorm(d); self.ff = nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(dr),nn.Linear(ff,d)); self.d2 = nn.Dropout(dr)
    def forward(self, x, ni):
        x = x + self.d1(self.at(self.n1(x), ni))
        return x + self.d2(self.ff(self.n2(x)))

class STTransformer(nn.Module):
    def __init__(self, N, dc, ds, L=48, d=64, nh=4, ntl=1, nsl=2, ff=128, dr=0.2, nc=2):
        super().__init__()
        self.N=N; self.L=L; self.d=d
        self.dp = nn.Linear(dc,d); self.sp = nn.Linear(ds,d)
        self.te = nn.Parameter(torch.randn(1,1,L,d)*.02)
        self.ne = nn.Parameter(torch.randn(1,N,1,d)*.02)
        self.in_ = nn.LayerNorm(d)
        enc = nn.TransformerEncoderLayer(d,nh,ff,dr,batch_first=True,norm_first=True,activation="gelu")
        self.tenc = nn.TransformerEncoder(enc, ntl)
        self.sblk = nn.ModuleList([SpatialBlock(d,nh,ff,dr) for _ in range(nsl)])
        self.cls  = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Dropout(dr),nn.Linear(d,nc))

    def forward(self, xd, xs, ni):
        B,N,T,C = xd.shape
        x = self.dp(xd) + self.sp(xs).unsqueeze(2)
        x = x + self.te[:,:,:T,:] + self.ne[:,:N,:,:]
        x = self.in_(x).reshape(B*N, T, self.d)
        x = self.tenc(x)
        nr = x.mean(1).reshape(B, N, self.d)
        for b in self.sblk: nr = b(nr, ni)
        return self.cls(nr)

# ── data loading ───────────────────────────────────────────────────────
set_seed(RANDOM_SEED)
print("Loading data …")
df = load_df(CSV_PATH)
labels = df[BINARY_LABEL_COL].values.astype(int)
tri, vi, tei = time_split(df, labels)

sc  = get_static_cols(df)
sr  = df[sc].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
ssc = StandardScaler().fit(sr[tri]).transform(sr).astype(np.float32)
tc  = np.stack([to_fixed_len(x) for x in df[SEQ_COL_TC]])
dm  = np.stack([to_fixed_len(x) for x in df[SEQ_COL_DM]])
tc  = StandardScaler().fit(tc[tri].reshape(-1,1)).transform(tc.reshape(-1,1)).reshape(tc.shape).astype(np.float32)
dm  = StandardScaler().fit(dm[tri].reshape(-1,1)).transform(dm.reshape(-1,1)).reshape(dm.shape).astype(np.float32)

lon_col  = resolve_lon(df)
gi = df[[GRID_COL,LAT_COL,lon_col]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
grid_ids = gi[GRID_COL].tolist(); months = sorted(df[MONTH_COL].unique().tolist())
g2i = {g:i for i,g in enumerate(grid_ids)}; m2i = {m:i for i,m in enumerate(months)}
M=len(months); N=len(grid_ids); D=ssc.shape[1]; T=FIXED_LEN

Xd = np.zeros((M,N,T,2),dtype=np.float32); Xs = np.zeros((M,N,D),dtype=np.float32)
print(f"Building panel: {M} months × {N} grids …")
for ri, row in df.iterrows():
    mi=m2i[row[MONTH_COL]]; ni=g2i[row[GRID_COL]]
    Xd[mi,ni,:,0]=tc[ri]; Xd[mi,ni,:,1]=dm[ri]; Xs[mi,ni]=ssc[ri]

A  = build_adj(gi, lon_col, K_NEIGHBORS)
An = norm_adj(A)
Xd_t = torch.tensor(Xd); Xs_t = torch.tensor(Xs); nb = build_nbr(A)

print(f"Data ready. X_dyn {tuple(Xd_t.shape)}  X_static {tuple(Xs_t.shape)}")

model = STTransformer(N, dc=2, ds=D, L=T, d=64, nh=4, ntl=1, nsl=2, ff=128, dr=0.)
model.eval()

# ── 1. FLOPs estimation ────────────────────────────────────────────────
def estimate_flops(M, N, T, d, K_nbr, ff=128, nh=4, nsl=2):
    """Manual FLOPs (MACs×2) estimation per forward pass."""
    flops = {}

    # input projections: dp(2→d) and sp(D→d), applied to every (M,N,T) position
    flops["dynamic_proj"]  = 2 * M * N * T * 2 * d          # Linear(2,d) × M×N×T
    flops["static_proj"]   = 2 * M * N * D * d              # Linear(D,d) × M×N (broadcast T implicit)

    # temporal self-attention: batch = M×N sequences of length T
    BN = M * N
    # QKV projections
    flops["temporal_QKV"]  = 2 * BN * T * d * d * 3
    # attention scores: BN × nh × T × T × hd
    flops["temporal_attn_score"]  = 2 * BN * nh * T * T * (d // nh)
    flops["temporal_attn_softmax"] = BN * nh * T * T          # approx
    # weighted sum: BN × nh × T × hd × T
    flops["temporal_attn_wsum"]   = 2 * BN * nh * T * T * (d // nh)
    # output proj
    flops["temporal_out_proj"] = 2 * BN * T * d * d
    # FFN: two linears
    flops["temporal_ffn1"] = 2 * BN * T * d * ff
    flops["temporal_ffn2"] = 2 * BN * T * ff * d

    # spatial attention (local KNN, nsl blocks)
    for _ in range(nsl):
        # QKV for each of M batches, N nodes
        flops.setdefault("spatial_QKV", 0)
        flops["spatial_QKV"] += 2 * M * N * d * d * 3
        # score: M × N × K × nh × hd
        flops.setdefault("spatial_attn_score", 0)
        flops["spatial_attn_score"] += 2 * M * N * K_nbr * nh * (d // nh)
        # weighted sum: M × N × K × nh × hd
        flops.setdefault("spatial_attn_wsum", 0)
        flops["spatial_attn_wsum"]  += 2 * M * N * K_nbr * nh * (d // nh)
        # out proj + FFN
        flops.setdefault("spatial_out_proj", 0)
        flops["spatial_out_proj"] += 2 * M * N * d * d
        flops.setdefault("spatial_ffn", 0)
        flops["spatial_ffn"] += 2 * M * N * (d*ff + ff*d)

    # classifier head: 2 linears over M×N
    flops["classifier"] = 2 * M * N * (d*d + d*2)

    return flops

K_avg = float((nb>=0).float().sum(1).mean().item())
flops_dict = estimate_flops(M, N, T, d=64, K_nbr=int(K_avg), ff=128, nh=4, nsl=2)
total_flops = sum(flops_dict.values())
total_mflops = total_flops / 1e6

# Group into components
groups = {
    "Input Projections":    ["dynamic_proj", "static_proj"],
    "Temporal Attention":   ["temporal_QKV", "temporal_attn_score", "temporal_attn_softmax",
                             "temporal_attn_wsum", "temporal_out_proj"],
    "Temporal FFN":         ["temporal_ffn1", "temporal_ffn2"],
    "Spatial Attention":    ["spatial_QKV", "spatial_attn_score", "spatial_attn_wsum", "spatial_out_proj"],
    "Spatial FFN":          ["spatial_ffn"],
    "Classifier":           ["classifier"],
}
group_flops = {k: sum(flops_dict.get(n, 0) for n in vs) for k, vs in groups.items()}

print(f"\n{'='*60}")
print("FLOPs ESTIMATION  (full batch M=12, N=1845, T=48)")
print(f"{'='*60}")
for grp, f in group_flops.items():
    print(f"  {grp:<25}  {f/1e6:>10.1f} MFLOPs  ({100*f/total_flops:.1f}%)")
print(f"  {'TOTAL':<25}  {total_mflops:>10.1f} MFLOPs  =  {total_mflops/1e3:.2f} GFLOPs")

# ── 2. Inference latency & throughput ─────────────────────────────────
print(f"\n{'='*60}")
print("INFERENCE LATENCY  (CPU, no grad)")
print(f"{'='*60}")

WARMUP = 3; REPEATS = 10
total_samples = M * N   # grid-month pairs per forward pass

with torch.no_grad():
    for _ in range(WARMUP):
        _ = model(Xd_t, Xs_t, nb)

    times_ms = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        _ = model(Xd_t, Xs_t, nb)
        times_ms.append((time.perf_counter() - t0) * 1000)

lat_mean = np.mean(times_ms)
lat_std  = np.std(times_ms)
lat_min  = np.min(times_ms)
lat_max  = np.max(times_ms)
throughput = total_samples / (lat_mean / 1000)

print(f"  Latency (mean ± std):  {lat_mean:.1f} ± {lat_std:.1f} ms")
print(f"  Latency (min / max):   {lat_min:.1f} / {lat_max:.1f} ms")
print(f"  Total samples/pass:    {total_samples:,}  (M×N grid-months)")
print(f"  Throughput:            {throughput:,.0f} grid-months / sec")
print(f"  Per-sample latency:    {lat_mean/total_samples*1000:.3f} µs / grid-month")

# ── 3. Per-module timing (hook-based) ─────────────────────────────────
module_times = defaultdict(list)
hooks = []

def make_hook(name):
    def hook(mod, inp, out):
        module_times[name].append(getattr(mod, "_t1", 0.0))
    return hook

def make_pre_hook(name):
    def pre_hook(mod, inp):
        mod._t1 = time.perf_counter()
    return pre_hook

named_mods_to_profile = {
    "dynamic_proj":      model.dp,
    "static_proj":       model.sp,
    "input_norm":        model.in_,
    "temporal_encoder":  model.tenc,
    "spatial_block_0":   model.sblk[0],
    "spatial_block_1":   model.sblk[1],
    "classifier":        model.cls,
}

for name, mod in named_mods_to_profile.items():
    hooks.append(mod.register_forward_pre_hook(make_pre_hook(name)))
    hooks.append(mod.register_forward_hook(make_hook(name)))

# Timing with hooks
HOOK_REPEATS = 5
hook_times_ms = defaultdict(list)

with torch.no_grad():
    for _ in range(HOOK_REPEATS):
        t_starts = {}
        # Reset
        for name, mod in named_mods_to_profile.items():
            mod._t1 = 0.

        # We need to override pre_hook to record start time and hook to record delta
        pass

# Simpler approach: time each component manually
print(f"\n{'='*60}")
print("PER-COMPONENT TIMING  (CPU, mean over 5 runs)")
print(f"{'='*60}")

comp_times = {}

with torch.no_grad():
    # Warm up
    Xd_t2 = Xd_t.clone(); Xs_t2 = Xs_t.clone()
    _ = model(Xd_t2, Xs_t2, nb)

    run_times = defaultdict(list)
    for _ in range(5):
        # dynamic proj
        B,N_,T_,C_ = Xd_t.shape
        t = time.perf_counter(); de = model.dp(Xd_t); run_times["dynamic_proj"].append(time.perf_counter()-t)

        t = time.perf_counter(); se = model.sp(Xs_t).unsqueeze(2); run_times["static_proj"].append(time.perf_counter()-t)

        x = de + se + model.te[:,:,:T_,:] + model.ne[:,:N_,:,:]
        t = time.perf_counter(); x = model.in_(x); run_times["input_norm"].append(time.perf_counter()-t)

        xr = x.reshape(B*N_, T_, model.d)
        t = time.perf_counter(); xr = model.tenc(xr); run_times["temporal_encoder"].append(time.perf_counter()-t)

        nr = xr.mean(1).reshape(B, N_, model.d)
        t = time.perf_counter(); nr = model.sblk[0](nr, nb); run_times["spatial_block_0"].append(time.perf_counter()-t)
        t = time.perf_counter(); nr = model.sblk[1](nr, nb); run_times["spatial_block_1"].append(time.perf_counter()-t)

        t = time.perf_counter(); _ = model.cls(nr); run_times["classifier"].append(time.perf_counter()-t)

for k, v in run_times.items():
    hooks and None  # suppress
    mean_ms = np.mean(v)*1000
    pct     = mean_ms / lat_mean * 100
    print(f"  {k:<22}  {mean_ms:>8.1f} ms  ({pct:5.1f}%)")
    comp_times[k] = mean_ms

for h in hooks: h.remove()

# ── 4. Memory delta during forward ────────────────────────────────────
print(f"\n{'='*60}")
print("MEMORY FOOTPRINT")
print(f"{'='*60}")

import tracemalloc, psutil, os as _os

# Static sizes
def tensor_mb(t): return t.element_size()*t.nelement()/1024**2

input_mb  = tensor_mb(Xd_t) + tensor_mb(Xs_t) + tensor_mb(nb)
param_mb  = sum(p.element_size()*p.numel() for p in model.parameters()) / 1024**2
total_params = sum(p.numel() for p in model.parameters())

# Activation memory estimate: intermediate tensors during forward
# Key activations: dyn_emb [M,N,T,d], after temporal [M*N,T,d], node_repr [M,N,d]
act_dyn_emb  = M*N*T*64*4 / 1024**2
act_temp_out = M*N*T*64*4 / 1024**2
act_node_repr= M*N*64*4 / 1024**2
act_total    = act_dyn_emb + act_temp_out + act_node_repr  # rough lower bound

# Tracemalloc for peak
gc.collect()
tracemalloc.start()
with torch.no_grad():
    _ = model(Xd_t, Xs_t, nb)
cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
tracemalloc.stop()

proc = psutil.Process(_os.getpid())
rss_mb = proc.memory_info().rss / 1024**2

print(f"  Input tensors (Xd+Xs+nb):      {input_mb:.2f} MB")
print(f"  Model parameters (fp32):       {param_mb:.4f} MB  ({total_params:,} params)")
print(f"  Activation estimate (key):     {act_total:.2f} MB  (dyn_emb+temp_out+node_repr)")
print(f"  tracemalloc peak (forward):    {peak_bytes/1024**2:.2f} MB  (Python-managed heap)")
print(f"  Process RSS (total):           {rss_mb:.1f} MB")
print(f"  GPU: not available (CPU run)")

# ── 5. Visualization ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("STTransformer Binary — Model Profiling Report", fontsize=15, fontweight="bold")

# (a) FLOPs breakdown (pie + bar)
ax = axes[0, 0]
grp_names = list(group_flops.keys())
grp_vals  = [v/1e6 for v in group_flops.values()]
colors_pie = plt.cm.tab10(np.linspace(0, 0.9, len(grp_names)))
wedges, texts, autotexts = ax.pie(
    grp_vals, labels=None, autopct="%1.1f%%", startangle=90,
    colors=colors_pie, pctdistance=0.75)
for at in autotexts: at.set_fontsize(8)
ax.legend(grp_names, loc="lower left", fontsize=7, framealpha=0.7)
ax.set_title(f"FLOPs Breakdown\n(Total: {total_mflops/1e3:.2f} GFLOPs)")

# (b) Latency distribution
ax = axes[0, 1]
ax.hist(times_ms, bins=min(REPEATS, 8), color="steelblue", edgecolor="white", alpha=0.85)
ax.axvline(lat_mean, color="red",    linestyle="--", linewidth=1.5, label=f"Mean {lat_mean:.1f} ms")
ax.axvline(lat_min,  color="green",  linestyle=":",  linewidth=1.2, label=f"Min  {lat_min:.1f} ms")
ax.axvline(lat_max,  color="orange", linestyle=":",  linewidth=1.2, label=f"Max  {lat_max:.1f} ms")
ax.set_xlabel("Latency (ms)")
ax.set_ylabel("Count")
ax.set_title(f"Inference Latency Distribution\n({REPEATS} runs, {WARMUP} warm-up, CPU)")
ax.legend(fontsize=8)

# (c) Per-component time breakdown
ax = axes[1, 0]
comp_names = list(comp_times.keys())
comp_vals  = [comp_times[k] for k in comp_names]
colors_bar = plt.cm.Oranges(np.linspace(0.4, 0.9, len(comp_names)))
bars = ax.barh(comp_names, comp_vals, color=colors_bar)
for bar, v in zip(bars, comp_vals):
    ax.text(bar.get_width()*1.01, bar.get_y()+bar.get_height()/2,
            f"{v:.1f} ms ({v/lat_mean*100:.0f}%)", va="center", fontsize=8)
ax.set_xlabel("Time (ms)")
ax.set_title("Per-Component Forward Time\n(mean over 5 runs, CPU)")
ax.set_xlim(0, max(comp_vals)*1.5)

# (d) Summary table
ax = axes[1, 1]
ax.axis("off")
rows = [
    ["Metric",                   "Value"],
    ["──────────────────",       "──────────────"],
    ["Total FLOPs",              f"{total_mflops/1e3:.3f} GFLOPs"],
    ["  Temporal encoder",       f"{group_flops['Temporal Attention']/1e6 + group_flops['Temporal FFN']/1e6:.1f} MFLOPs ({(group_flops['Temporal Attention']+group_flops['Temporal FFN'])/total_flops*100:.0f}%)"],
    ["  Spatial blocks (×2)",    f"{(group_flops['Spatial Attention']+group_flops['Spatial FFN'])/1e6:.1f} MFLOPs ({(group_flops['Spatial Attention']+group_flops['Spatial FFN'])/total_flops*100:.0f}%)"],
    ["──────────────────",       "──────────────"],
    ["Inference latency",        f"{lat_mean:.1f} ± {lat_std:.1f} ms"],
    ["  Min / Max",              f"{lat_min:.1f} / {lat_max:.1f} ms"],
    ["Throughput",               f"{throughput:,.0f} grid-months/s"],
    ["Per-sample latency",       f"{lat_mean/total_samples*1000:.2f} µs"],
    ["──────────────────",       "──────────────"],
    ["Total parameters",         f"{total_params:,}"],
    ["Model size (fp32)",        f"{param_mb:.4f} MB"],
    ["Input data size",          f"{input_mb:.2f} MB"],
    ["Key activation memory",    f"{act_total:.2f} MB"],
    ["Process RSS",              f"{rss_mb:.0f} MB"],
    ["──────────────────",       "──────────────"],
    ["Batch shape (M×N)",        f"{M}×{N} = {M*N:,}"],
    ["Seq length (T)",           f"{T}"],
    ["d_model / heads",         "64 / 4"],
    ["KNN K (avg degree)",       f"{K_avg:.1f}"],
    ["Device",                   "CPU"],
]
tbl = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="left")
tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1.05, 1.38)
ax.set_title("Summary")

plt.tight_layout()
out = str(Path(SAVE_DIR) / "model_profiling.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nFigure saved: {out}")
