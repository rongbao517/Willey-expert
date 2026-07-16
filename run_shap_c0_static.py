"""
SHAP analysis for DRAG-Net — class 0 (site-selection minority) only.

Explains P(class=0) for 200 test samples drawn from class 0.
Perturbs only the 13 static features (TC/DM kept at actual panel values).

Outputs saved to saved_models_robustness/shap_c0/  (does NOT touch shap/)
  shap_c0_raw.npy          -- [N, 13] SHAP values for P(class=0)
  shap_c0_feat.npy         -- [N, 13] original (unscaled) feature values
  shap_c0_done_rows.npy    -- checkpoint: explained row indices
  beeswarm_c0_<N>.png      -- beeswarm plot
  global_shap_c0_<N>.png   -- bar chart
"""

import ast
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import shap
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# ── CONFIG ────────────────────────────────────────────────────────────────────
CSV_PATH   = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
CKPT_PATH  = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_agg_improved_v2/agg_dgru_recency_best.pt')
OUT_DIR    = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness/shap_c0')
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE        = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_FIXED_LEN = 64
K_NEIGHBORS   = 8
LABEL_MAP     = {0: 0, 1: 1, 2: 1}
BIN_COL       = '_binary_label'
BG_PER_CLASS  = 5
TARGET_N      = 200   # class-0 samples to explain
RANDOM_SEED   = 42
DONE_FILE     = OUT_DIR / 'shap_c0_done_rows.npy'

rng = np.random.default_rng(RANDOM_SEED)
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
        w   = torch.softmax(
            self.score(x).squeeze(-1) + torch.sigmoid(self.log_decay)*pos.unsqueeze(0), 1)
        return (x*w.unsqueeze(-1)).sum(1), w

class GatedSpatialBlock(nn.Module):
    def __init__(self, d, nhead, ff, drop):
        super().__init__()
        hd=d//nhead; self.nhead=nhead; self.hd=hd; self.scale=hd**-.5
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d)
        self.v=nn.Linear(d,d); self.o=nn.Linear(d,d)
        self.dr=nn.Dropout(drop)
        self.gate=nn.Sequential(nn.Linear(d*2,d),nn.Sigmoid())
        self.d1=nn.Dropout(drop)
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.ffn=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(drop),nn.Linear(ff,d))
        self.d2=nn.Dropout(drop)
    def _attn(self, x, ni):
        B,N,D=x.shape; K=ni.shape[1]
        q=self.q(x).view(B,N,self.nhead,self.hd)
        k=self.k(x).view(B,N,self.nhead,self.hd)
        v=self.v(x).view(B,N,self.nhead,self.hd)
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
        RNN=nn.LSTM if rnn_type.lower()=='lstm' else nn.GRU
        rod=hidden_size*(2 if bidirectional else 1)
        kw=dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1,hidden_size,**kw); self.rnn_dm=RNN(1,hidden_size,**kw)
        self.pool_tc=RecencyBiasedAttnPool(rod); self.pool_dm=RecencyBiasedAttnPool(rod)
        self.static_encoder=nn.Sequential(
            nn.LayerNorm(static_dim),nn.Linear(static_dim,rod),nn.GELU(),nn.Dropout(dropout))
        self.cross_modal_gate=nn.Sequential(nn.Linear(rod*3,rod),nn.Sigmoid())
        self.fusion_proj=nn.Sequential(
            nn.LayerNorm(rod*2),nn.Linear(rod*2,d_model),nn.GELU(),nn.Dropout(dropout))
        self.spatial_blocks=nn.ModuleList([
            GatedSpatialBlock(d_model,nhead,dim_feedforward,dropout)
            for _ in range(num_spatial_layers)])
        self.classifier=nn.Sequential(
            nn.LayerNorm(d_model),nn.Linear(d_model,d_model),
            nn.GELU(),nn.Dropout(dropout),nn.Linear(d_model,num_classes))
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

# ── DATA ──────────────────────────────────────────────────────────────────────
def resolve_lon(df):
    for c in ['Longtitude','Longitude']:
        if c in df.columns: return c
    raise ValueError

def get_static_cols(df):
    lon=resolve_lon(df)
    cands=['Latitude',lon,'Area Type','Dist_km','Avg_House_Price',
           'month_sin','month_cos','Avg_Temp','Avg_Wind_km_h',
           'Avg_Humidity_%','Avg_Visibility_km','Avg_Cloud_%','Avg_Shortwave_W_m2']
    return [c for c in cands if c in df.columns]

def to_fixed(v, L):
    try: a=ast.literal_eval(str(v)); a=[float(x) for x in a]
    except: a=[]
    return np.asarray(a[:L] if len(a)>=L else a+[0.]*(L-len(a)), dtype=np.float32)

print('Loading data...')
df = pd.read_csv(CSV_PATH)
df.columns=[str(c).strip() for c in df.columns]
df[BIN_COL]=df['label'].map(LABEL_MAP)
df=df.dropna(subset=[BIN_COL,'Traffic Congestion','Demand']).copy().reset_index(drop=True)
df[BIN_COL]=df[BIN_COL].astype(int)
sc=get_static_cols(df)

months=sorted(df['month'].unique().tolist())
tr_idx=df.index[df['month'].isin(set(months[:6]))].to_numpy()
te_idx=df.index[df['month'].isin(set(months[9:]))].to_numpy()

tc_raw=np.stack([to_fixed(v,MAX_FIXED_LEN) for v in df['Traffic Congestion']])
dm_raw=np.stack([to_fixed(v,MAX_FIXED_LEN) for v in df['Demand']])
tc_sc_fit=StandardScaler().fit(tc_raw[tr_idx].reshape(-1,1))
dm_sc_fit=StandardScaler().fit(dm_raw[tr_idx].reshape(-1,1))
tc_s=tc_sc_fit.transform(tc_raw.reshape(-1,1)).reshape(tc_raw.shape).astype(np.float32)
dm_s=dm_sc_fit.transform(dm_raw.reshape(-1,1)).reshape(dm_raw.shape).astype(np.float32)

static_raw=df[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
st_sc_fit=StandardScaler().fit(static_raw[tr_idx])
static_s=st_sc_fit.transform(static_raw).astype(np.float32)

gmap={g:i for i,g in enumerate(sorted(df['Grid ID'].unique()))}
mmap={m:i for i,m in enumerate(months)}
N_g=len(gmap); D=len(sc); M=len(months)

lon_col=resolve_lon(df)
grid_info=df[['Grid ID','Latitude',lon_col]].drop_duplicates('Grid ID').sort_values('Grid ID').reset_index(drop=True)
coords=grid_info[['Latitude',lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
_,neigh=NearestNeighbors(n_neighbors=min(K_NEIGHBORS+1,N_g)).fit(coords).kneighbors(coords)
A=np.zeros((N_g,N_g),dtype=np.float32)
for i,ns in enumerate(neigh):
    for j in ns[1:]: A[i,j]=A[j,i]=1.
max_deg=max((A[i]>0).sum()+1 for i in range(N_g))
ni_np=np.full((N_g,max_deg),-1,dtype=np.int64)
for i in range(N_g): nb=[i]+list(np.where(A[i]>0)[0]); ni_np[i,:len(nb)]=nb
ni_t=torch.tensor(ni_np,device=DEVICE)

m_all=np.array([mmap[df['month'].iloc[i]] for i in range(len(df))],dtype=np.int64)
n_all=np.array([gmap[df['Grid ID'].iloc[i]] for i in range(len(df))],dtype=np.int64)

ckpt=torch.load(CKPT_PATH,map_location=DEVICE,weights_only=False)
p=ckpt['params']; T_EFF=int(p['fixed_len'])
print(f'T_EFF={T_EFF}')

Xd_np=np.zeros((M,N_g,T_EFF,2),dtype=np.float32)
Xs_np=np.zeros((M,N_g,D),dtype=np.float32)
Xd_np[m_all,n_all,:,0]=tc_s[:,:T_EFF]
Xd_np[m_all,n_all,:,1]=dm_s[:,:T_EFF]
Xs_np[m_all,n_all]=static_s

Xd_base=torch.tensor(Xd_np,device=DEVICE)
Xs_base=torch.tensor(Xs_np,device=DEVICE)

print('Loading model...')
model=AGGDGRURecency(
    num_nodes=N_g, static_dim=D,
    rnn_type=p['rnn_type'], hidden_size=p['hidden_size'],
    num_layers=p['num_layers'], bidirectional=p['bidirectional'],
    d_model=p['d_model'], nhead=p['nhead'],
    num_spatial_layers=p['num_spatial_layers'],
    dim_feedforward=p['dim_feedforward'], dropout=p['dropout'],
).to(DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

FEAT_STAT = sc

# ── SAMPLES ───────────────────────────────────────────────────────────────────
test_samples_c0 = []
for row_i in te_idx:
    if int(df[BIN_COL].iloc[row_i]) != 0:
        continue
    m_i=mmap[df['month'].iloc[row_i]]; n_i=gmap[df['Grid ID'].iloc[row_i]]
    st_feat=static_s[row_i]
    st_orig=static_raw[row_i]
    test_samples_c0.append((m_i, n_i, st_feat, st_orig, row_i))

print(f'Class-0 test samples available: {len(test_samples_c0)}')

# Background: mix from both classes in test set
test_all = []
for row_i in te_idx:
    m_i=mmap[df['month'].iloc[row_i]]; n_i=gmap[df['Grid ID'].iloc[row_i]]
    st_feat=static_s[row_i]; lbl=int(df[BIN_COL].iloc[row_i])
    test_all.append((m_i, n_i, st_feat, lbl))
bg_c0_pool=[s for s in test_all if s[3]==0]
bg_c1_pool=[s for s in test_all if s[3]==1]
bg_c0_idx=rng.choice(len(bg_c0_pool), min(BG_PER_CLASS, len(bg_c0_pool)), replace=False)
bg_c1_idx=rng.choice(len(bg_c1_pool), min(BG_PER_CLASS, len(bg_c1_pool)), replace=False)
bg_set=[bg_c0_pool[i] for i in bg_c0_idx]+[bg_c1_pool[i] for i in bg_c1_idx]
background_flat=np.stack([s[2] for s in bg_set])

# Append mode
if (OUT_DIR/'shap_c0_raw.npy').exists() and DONE_FILE.exists():
    prev_shap   = np.load(OUT_DIR/'shap_c0_raw.npy')
    prev_feat   = np.load(OUT_DIR/'shap_c0_feat.npy')
    done_rows   = set(int(x) for x in np.load(DONE_FILE))
    print(f'Resuming: {len(prev_shap)} existing samples, {len(done_rows)} done rows.')
else:
    prev_shap = np.zeros((0, len(sc)), dtype=np.float32)
    prev_feat = np.zeros((0, len(sc)), dtype=np.float32)
    done_rows = set()
    print('Starting fresh.')

remaining = [s for s in test_samples_c0 if s[4] not in done_rows]
n_needed   = max(0, TARGET_N - len(prev_shap))
explain_set = []
if n_needed > 0 and remaining:
    chosen = rng.choice(len(remaining), min(n_needed, len(remaining)), replace=False)
    explain_set = [remaining[i] for i in chosen]

print(f'Already done: {len(prev_shap)}  |  This run: {len(explain_set)}  |  Target: {TARGET_N}')

# ── PREDICTOR: returns P(class=0) ────────────────────────────────────────────
def make_static_predictor_c0(m_idx, n_idx):
    def predict(X_st: np.ndarray) -> np.ndarray:
        X_st = np.asarray(X_st, dtype=np.float32)
        B = X_st.shape[0]
        probs = np.zeros(B, dtype=np.float32)
        with torch.no_grad():
            for b in range(B):
                Xs = Xs_base.clone()
                Xs[m_idx, n_idx] = torch.tensor(X_st[b], device=DEVICE)
                logits = model(Xd_base, Xs, ni_t)
                # P(class=0) — site-selection minority
                probs[b] = torch.softmax(logits, -1)[m_idx, n_idx, 0].item()
        return probs
    return predict

# ── RUN SHAP ──────────────────────────────────────────────────────────────────
print(f'\nRunning SHAP (class-0, P(class=0)) for {len(explain_set)} samples...')
new_shap  = []
new_feat  = []
new_rows  = []

for i,(m_idx,n_idx,st_scaled,st_orig,row_i) in enumerate(explain_set):
    print(f'  [{i+1}/{len(explain_set)}] row={row_i} m={m_idx} n={n_idx}', flush=True)
    predictor = make_static_predictor_c0(m_idx, n_idx)
    explainer = shap.PermutationExplainer(predictor, background_flat,
                                          feature_names=FEAT_STAT)
    sv = explainer(st_scaled.reshape(1, -1))
    new_shap.append(sv.values[0])
    new_feat.append(st_orig)
    new_rows.append(row_i)
    if (i+1) % 10 == 0 or (i+1) == len(explain_set):
        merged_shap = np.concatenate([prev_shap, np.stack(new_shap)], axis=0)
        merged_feat = np.concatenate([prev_feat, np.stack(new_feat)], axis=0)
        merged_rows = np.array(sorted(done_rows | set(new_rows)), dtype=np.int64)
        np.save(OUT_DIR/'shap_c0_raw.npy',      merged_shap)
        np.save(OUT_DIR/'shap_c0_feat.npy',     merged_feat)
        np.save(DONE_FILE,                        merged_rows)
        print(f'  [checkpoint: {len(merged_shap)} total]', flush=True)

if new_shap:
    all_shap = np.concatenate([prev_shap, np.stack(new_shap)], axis=0)
    all_feat = np.concatenate([prev_feat, np.stack(new_feat)], axis=0)
else:
    all_shap, all_feat = prev_shap, prev_feat

N_total = len(all_shap)
print(f'\nTotal class-0 samples explained: {N_total}')

# ── PLOTS ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({'savefig.dpi': 200, 'font.size': 12,
                     'axes.titlesize': 13, 'figure.dpi': 100})

def make_explanation(sv, fv):
    return shap.Explanation(values=sv, data=fv, feature_names=FEAT_STAT)

exp_all = make_explanation(all_shap, all_feat)
shap.plots.beeswarm(exp_all, max_display=len(FEAT_STAT), show=False)
fig = plt.gcf(); fig.set_size_inches(9, 7)
plt.title(f'SHAP Beeswarm — DRAG-Net (class=0, site-selection, n={N_total})',
          fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT_DIR/f'beeswarm_c0_{N_total}.png', bbox_inches='tight')
plt.close(); print(f'Saved: beeswarm_c0_{N_total}.png')

mean_abs = np.abs(all_shap).mean(axis=0)
order = np.argsort(mean_abs)
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh([FEAT_STAT[i] for i in order], mean_abs[order], color='#2F7BBF', alpha=0.9)
ax.set_xlabel('mean(|SHAP|) for P(class=0)', fontsize=12)
ax.set_title(f'Global SHAP importance (class=0, n={N_total}) — DRAG-Net', fontsize=13)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
fig.savefig(OUT_DIR/f'global_shap_c0_{N_total}.png', bbox_inches='tight')
plt.close(); print(f'Saved: global_shap_c0_{N_total}.png')

print(f'\nAll outputs saved to: {OUT_DIR}')
