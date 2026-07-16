"""
Supplement robustness CSV with two missing levels for AGG-DGRU (DRAG-Net):
  missing_data:   level=0.4
  gaussian_noise: level=1.5

Appends new rows to robustness_all_models_recency.csv, then regenerates
the 5-group bar chart:  robustness_dragnet_bar_D_5grp.png
"""

import ast, random
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (f1_score, precision_score, recall_score,
                              balanced_accuracy_score, accuracy_score)

# ── CONFIG ────────────────────────────────────────────────────────────────────
CSV_PATH     = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
ROB_DIR      = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness')
ROB_CSV      = ROB_DIR / 'robustness_all_models_recency.csv'
RECENCY_CKPT = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_agg_improved_v2/agg_dgru_recency_best.pt')
OUT_PNG      = ROB_DIR / 'robustness_dragnet_bar_D_5grp.png'

NEW_LEVELS = {
    'missing_data':   [0.4],
    'gaussian_noise': [1.5],
}
N_SEEDS       = 5
OUTLIER_MAG   = 5.0
MAX_FIXED_LEN = 64
K_NEIGHBORS   = 8

LABEL_MAP = {0:0, 1:1, 2:1}
LAT_COL   = 'Latitude'; LON_CANDS = ['Longtitude','Longitude']
GRID_COL  = 'Grid ID';  MONTH_COL = 'month'; LABEL_COL = 'label'
SEQ_TC    = 'Traffic Congestion'; SEQ_DM = 'Demand'
BIN_COL   = '_binary_label'

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {DEVICE}')

# ── MODEL ─────────────────────────────────────────────────────────────────────
class RecencyBiasedAttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score     = nn.Linear(d, 1)
        self.log_decay = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        T   = x.shape[1]
        pos = torch.arange(T, device=x.device).float() / T
        w   = torch.softmax(self.score(x).squeeze(-1) +
                            torch.sigmoid(self.log_decay)*pos.unsqueeze(0), 1)
        return (x*w.unsqueeze(-1)).sum(1), w

class GatedSpatialBlock(nn.Module):
    def __init__(self, d, nhead, ff, drop):
        super().__init__()
        hd = d//nhead; self.nhead=nhead; self.hd=hd; self.scale=hd**-.5
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d)
        self.v=nn.Linear(d,d); self.o=nn.Linear(d,d)
        self.dr=nn.Dropout(drop)
        self.gate=nn.Sequential(nn.Linear(d*2,d),nn.Sigmoid())
        self.d1=nn.Dropout(drop)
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
        rod = hidden_size*(2 if bidirectional else 1)
        kw  = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                   dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1,hidden_size,**kw); self.rnn_dm=RNN(1,hidden_size,**kw)
        self.pool_tc=RecencyBiasedAttnPool(rod); self.pool_dm=RecencyBiasedAttnPool(rod)
        self.static_encoder=nn.Sequential(nn.LayerNorm(static_dim),nn.Linear(static_dim,rod),nn.GELU(),nn.Dropout(dropout))
        self.cross_modal_gate=nn.Sequential(nn.Linear(rod*3,rod),nn.Sigmoid())
        self.fusion_proj=nn.Sequential(nn.LayerNorm(rod*2),nn.Linear(rod*2,d_model),nn.GELU(),nn.Dropout(dropout))
        self.spatial_blocks=nn.ModuleList([GatedSpatialBlock(d_model,nhead,dim_feedforward,dropout) for _ in range(num_spatial_layers)])
        self.classifier=nn.Sequential(nn.LayerNorm(d_model),nn.Linear(d_model,d_model),nn.GELU(),nn.Dropout(dropout),nn.Linear(d_model,num_classes))
    def forward(self, x_dyn, x_static, ni):
        B,N,T,_=x_dyn.shape
        tc=x_dyn[...,0:1].reshape(B*N,T,1); dm=x_dyn[...,1:2].reshape(B*N,T,1)
        st=x_static.reshape(B*N,-1)
        e_tc,_=self.pool_tc(self.rnn_tc(tc)[0]); e_dm,_=self.pool_dm(self.rnn_dm(dm)[0])
        e_st=self.static_encoder(st)
        gate=self.cross_modal_gate(torch.cat([e_tc,e_dm,e_st],-1))
        fused=self.fusion_proj(torch.cat([gate*e_tc+(1-gate)*e_dm,e_st],-1))
        nr=fused.reshape(B,N,-1)
        for b in self.spatial_blocks: nr=b(nr,ni)
        return self.classifier(nr)

# ── UTILS ─────────────────────────────────────────────────────────────────────
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def resolve_lon(df):
    for c in LON_CANDS:
        if c in df.columns: return c
    raise ValueError

def get_static_cols(df):
    lon = resolve_lon(df)
    cands = [LAT_COL, lon, 'Area Type','Dist_km','Avg_House_Price',
             'month_sin','month_cos','Avg_Temp','Avg_Wind_km_h',
             'Avg_Humidity_%','Avg_Visibility_km','Avg_Cloud_%','Avg_Shortwave_W_m2']
    return [c for c in cands if c in df.columns]

def parse_list(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try:
        p = ast.literal_eval(str(v))
        return p if isinstance(p,(list,tuple)) else []
    except: return []

def to_fixed(v, L):
    arr=[float(x) for x in parse_list(v)]
    return np.asarray(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)),dtype=np.float32)

def compute_metrics(yt, yp):
    yt,yp = np.asarray(yt).astype(int), np.asarray(yp).astype(int)
    return dict(
        f1_macro    =float(f1_score(yt,yp,average='macro',zero_division=0)),
        f1_0        =float(f1_score(yt,yp,pos_label=0,zero_division=0)),
        f1_1        =float(f1_score(yt,yp,pos_label=1,zero_division=0)),
        prec_0      =float(precision_score(yt,yp,pos_label=0,zero_division=0)),
        rec_0       =float(recall_score(yt,yp,pos_label=0,zero_division=0)),
        balanced_acc=float(balanced_accuracy_score(yt,yp)),
        acc         =float(accuracy_score(yt,yp)),
    )

# ── DATA ──────────────────────────────────────────────────────────────────────
print('Loading data...')
df = pd.read_csv(CSV_PATH)
df.columns = [str(c).strip() for c in df.columns]
df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP)
df = df.dropna(subset=[BIN_COL,SEQ_TC,SEQ_DM]).copy().reset_index(drop=True)
df[BIN_COL] = df[BIN_COL].astype(int)
lon_col = resolve_lon(df)
sc = get_static_cols(df)

months = sorted(df[MONTH_COL].unique().tolist())
tr_m = set(months[:6]); va_m = set(months[6:9]); te_m = set(months[9:])
tr_idx = df.index[df[MONTH_COL].isin(tr_m)].to_numpy()
va_idx = df.index[df[MONTH_COL].isin(va_m)].to_numpy()
te_idx = df.index[df[MONTH_COL].isin(te_m)].to_numpy()

static_raw = df[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
static_scaler = StandardScaler().fit(static_raw[tr_idx])
static_sc     = static_scaler.transform(static_raw).astype(np.float32)

tc_raw = np.stack([to_fixed(v,MAX_FIXED_LEN) for v in df[SEQ_TC]])
dm_raw = np.stack([to_fixed(v,MAX_FIXED_LEN) for v in df[SEQ_DM]])
tc_scaler = StandardScaler().fit(tc_raw[tr_idx].reshape(-1,1))
dm_scaler = StandardScaler().fit(dm_raw[tr_idx].reshape(-1,1))
tc_var = tc_raw[tr_idx].var()
dm_var = dm_raw[tr_idx].var()

grid_info = df[[GRID_COL,LAT_COL,lon_col]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
grid_ids  = grid_info[GRID_COL].tolist()
gmap={g:i for i,g in enumerate(grid_ids)}
mmap={m:i for i,m in enumerate(months)}
N_g,D,M = len(grid_ids),len(sc),len(months)

# Spatial neighbor index
coords = grid_info[[LAT_COL,lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
k_eff  = min(K_NEIGHBORS+1,N_g)
_,neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
A = np.zeros((N_g,N_g),dtype=np.float32)
for i,ns in enumerate(neigh):
    for j in ns[1:]: A[i,j]=A[j,i]=1.
max_deg = max((A[i]>0).sum()+1 for i in range(N_g))
ni_np = np.full((N_g,max_deg),-1,dtype=np.int64)
for i in range(N_g):
    nb=[i]+[j for j in np.where(A[i]>0)[0].tolist()]
    ni_np[i,:len(nb)] = nb
ni_t = torch.tensor(ni_np,device=DEVICE)

# Panel masks
m_all = np.array([mmap[row[MONTH_COL]] for _,row in df.iterrows()],dtype=np.int64)
n_all = np.array([gmap[row[GRID_COL]]  for _,row in df.iterrows()],dtype=np.int64)
X_static_np = np.zeros((M,N_g,D),dtype=np.float32)
y_np        = np.full((M,N_g),-1,dtype=np.int64)
te_mask_np  = np.zeros((M,N_g),dtype=bool)
va_mask_np  = np.zeros((M,N_g),dtype=bool)
X_static_np[m_all,n_all] = static_sc
y_np[m_all,n_all]        = df[BIN_COL].values.astype(np.int64)
te_mask_np[m_all[te_idx],n_all[te_idx]] = True
va_mask_np[m_all[va_idx],n_all[va_idx]] = True
X_static_t = torch.tensor(X_static_np,device=DEVICE)
y_t        = torch.tensor(y_np,device=DEVICE)
te_mask_t  = torch.tensor(te_mask_np,device=DEVICE)
va_mask_t  = torch.tensor(va_mask_np,device=DEVICE)

# ── LOAD MODEL ────────────────────────────────────────────────────────────────
print('Loading AGG-DGRU recency checkpoint...')
ckpt = torch.load(RECENCY_CKPT, map_location=DEVICE, weights_only=False)
p    = ckpt['params']
T_EFF = int(p['fixed_len'])
agg_model = AGGDGRURecency(
    num_nodes=N_g, static_dim=D,
    rnn_type=p['rnn_type'], hidden_size=p['hidden_size'],
    num_layers=p['num_layers'], bidirectional=p['bidirectional'],
    d_model=p['d_model'], nhead=p['nhead'],
    num_spatial_layers=p['num_spatial_layers'],
    dim_feedforward=p['dim_feedforward'], dropout=p['dropout'],
).to(DEVICE)
agg_model.load_state_dict(ckpt['model_state_dict'])
agg_model.eval()
THRESHOLD = float(ckpt['threshold'])
print(f'  threshold={THRESHOLD:.3f}  T_eff={T_EFF}')

# ── PERTURBATION + EVAL HELPERS ───────────────────────────────────────────────
def perturb(tc_a, dm_a, scenario, level, seed):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    tc_p=tc_a.copy(); dm_p=dm_a.copy()
    if scenario=='missing_data':
        for arr in [tc_p,dm_p]: arr[rng.random(arr.shape)<level]=0.
    elif scenario=='gaussian_noise':
        tc_p += rng.normal(0,level*np.sqrt(tc_var),tc_a.shape).astype(np.float32)
        dm_p += rng.normal(0,level*np.sqrt(dm_var),dm_a.shape).astype(np.float32)
    elif scenario=='point_outliers':
        for arr,sig in [(tc_p,np.sqrt(tc_var)),(dm_p,np.sqrt(dm_var))]:
            mask=rng.random(arr.shape)<level
            arr[mask]=rng.choice([-1.,1.],size=mask.sum())*OUTLIER_MAG*sig
    return tc_p, dm_p

_m_idx = np.array([mmap[row[MONTH_COL]] for _, row in df.iterrows()], dtype=np.int64)
_n_idx = np.array([gmap[row[GRID_COL]]  for _, row in df.iterrows()], dtype=np.int64)

def rebuild_panel(tc_a, dm_a):
    tc_s=tc_scaler.transform(tc_a.reshape(-1,1)).reshape(tc_a.shape).astype(np.float32)
    dm_s=dm_scaler.transform(dm_a.reshape(-1,1)).reshape(dm_a.shape).astype(np.float32)
    Xd=np.zeros((M,N_g,T_EFF,2),dtype=np.float32)
    Xd[_m_idx,_n_idx,:,0]=tc_s[:,:T_EFF]
    Xd[_m_idx,_n_idx,:,1]=dm_s[:,:T_EFF]
    return torch.tensor(Xd,device=DEVICE)

@torch.no_grad()
def eval_agg(tc_a, dm_a):
    Xd=rebuild_panel(tc_a,dm_a)
    prob=torch.softmax(agg_model(Xd,X_static_t,ni_t),-1)[...,1]
    p_te=prob[te_mask_t].cpu().numpy()
    y_te=y_t[te_mask_t].cpu().numpy()
    return compute_metrics(y_te,(p_te>=THRESHOLD).astype(int))

# ── RUN NEW LEVELS ────────────────────────────────────────────────────────────
print('\nRunning new perturbation levels...')
new_rows = []
for scenario, levels in NEW_LEVELS.items():
    for level in levels:
        vals=[]
        for seed_i in range(N_SEEDS):
            tc_p,dm_p = perturb(tc_raw.copy(),dm_raw.copy(),scenario,level,seed_i)
            m_res = eval_agg(tc_p, dm_p)
            new_rows.append({'model':'AGG-DGRU','scenario':scenario,'level':level,'seed':seed_i,**m_res})
            vals.append(m_res['f1_macro'])
        print(f'  {scenario} level={level}  F1_macro={np.mean(vals):.4f}±{np.std(vals):.4f}')

# ── APPEND TO CSV ─────────────────────────────────────────────────────────────
existing = pd.read_csv(ROB_CSV)
# guard: don't double-append
for row in new_rows:
    mask = ((existing['model']==row['model']) &
            (existing['scenario']==row['scenario']) &
            (existing['level']==row['level']) &
            (existing['seed']==row['seed']))
    if mask.any():
        print(f"WARNING: ({row['model']},{row['scenario']},level={row['level']},seed={row['seed']}) already in CSV — skipping append")
        new_rows = [r for r in new_rows if not (
            r['model']==row['model'] and r['scenario']==row['scenario'] and
            r['level']==row['level'] and r['seed']==row['seed'])]
        break

if new_rows:
    updated = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    updated.to_csv(ROB_CSV, index=False)
    print(f'\nAppended {len(new_rows)} rows → {ROB_CSV}')
else:
    print('Nothing new to append.')
    updated = existing

# ── REGENERATE BAR CHART (5 groups per scenario) ─────────────────────────────
if OUT_PNG.exists():
    import sys; sys.exit(f'ERROR: {OUT_PNG} already exists.')

drag = updated[updated['model']=='AGG-DGRU'].copy()
drag['model'] = drag['model'].replace('AGG-DGRU','DRAG-Net')
agg_df = (drag.groupby(['model','scenario','level'])['f1_macro']
              .agg(['mean','std']).reset_index())

# Target 5-level sets (drop old extremes, use new intermediate level)
KEEP = {
    'missing_data':   [0.0, 0.1, 0.2, 0.3, 0.4],
    'gaussian_noise': [0.0, 0.5, 1.0, 1.5, 2.0],
    'point_outliers': [0.0, 0.05, 0.10, 0.20, 0.30],
}

SCENARIOS = {'missing_data':'Missing Data',
             'gaussian_noise':'Gaussian Noise',
             'point_outliers':'Point Outliers'}

BAR_COLOR='#e74c3c'; ERR_COLOR='#8e1c0e'

fig, axes = plt.subplots(1,3,figsize=(15,5.5))
fig.suptitle('DRAG-Net Robustness Evaluation',fontsize=14,fontweight='bold',y=1.01)

for ax,(scenario,title) in zip(axes,SCENARIOS.items()):
    sub = agg_df[(agg_df['scenario']==scenario) &
                 (agg_df['level'].isin(KEEP[scenario]))].sort_values('level').reset_index(drop=True)
    x = np.arange(len(sub))
    bars = ax.bar(x, sub['mean'], width=0.55, color=BAR_COLOR, alpha=0.85,
                  yerr=sub['std'], error_kw=dict(ecolor=ERR_COLOR,capsize=4,lw=1.4), zorder=3)
    for rect,val,err in zip(bars,sub['mean'],sub['std']):
        ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()+err+0.012,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#333333')
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in sub['level']],fontsize=9)
    ax.set_xlabel('Perturbation Level',fontsize=11)
    ax.set_ylabel('F1-macro',fontsize=11)
    ax.set_title(title,fontsize=12,fontweight='bold')
    ax.set_ylim(0.0,1.10)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    ax.grid(axis='y',alpha=0.35,ls='--',zorder=0)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.tight_layout()
fig.savefig(OUT_PNG,dpi=150,bbox_inches='tight')
plt.close()
print(f'Saved: {OUT_PNG}')
