"""
SHAP interpretability analysis for DRAG-Net (AGGDGRURecency).

Strategy: for each explained test sample (m_idx, n_idx), create a local
PermutationExplainer that replaces only that node's features in the full
panel, keeping all other nodes fixed. This preserves the spatial graph
context while attributing importance to the 77 per-node features:
  TC_0..TC_31  (32 timesteps, Traffic Congestion)
  DM_0..DM_31  (32 timesteps, Demand)
  13 static features (Lat, Lon, Area_Type, Dist_km, House_Price,
                       month_sin, month_cos, Temp, Wind, Humidity,
                       Visibility, Cloud, Shortwave)

Outputs (saved to saved_models_robustness/shap/):
  global_mean_abs_shap.csv / .png   -- overall feature importance bar
  grouped_shap.csv / .png           -- TC_all, DM_all, per static feature
  time_aggregated_shap.csv / .png   -- |TC_t|+|DM_t| per timestep
  class_conditional_shap.csv / .png -- congested vs non-congested
  attention_shap_corr.csv / .png    -- RecencyAttn vs SHAP (Spearman)
  shap_values_raw.npy               -- full [N_samples, 77] SHAP array
"""

import ast, random, sys, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import shap
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import f1_score

# ── CONFIG ────────────────────────────────────────────────────────────────────
CSV_PATH     = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
CKPT_PATH    = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_agg_improved_v2/agg_dgru_recency_best.pt')
OUT_DIR      = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness/shap')
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE        = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_FIXED_LEN = 64
K_NEIGHBORS   = 8
LABEL_MAP     = {0: 0, 1: 1, 2: 1}
BIN_COL       = '_binary_label'
BG_PER_CLASS  = 5    # background samples per class for SHAP
EXP_PER_CLASS = 10   # samples per class to explain
RANDOM_SEED   = 42

rng = np.random.default_rng(RANDOM_SEED)
print(f'Device: {DEVICE}')

# ── MODEL DEFINITION ──────────────────────────────────────────────────────────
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
        hd = d // nhead; self.nhead=nhead; self.hd=hd; self.scale=hd**-.5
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
        RNN = nn.LSTM if rnn_type.lower()=='lstm' else nn.GRU
        rod  = hidden_size*(2 if bidirectional else 1)
        kw   = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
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
    def get_attn_weights(self, x_dyn, x_static, ni):
        """Return recency attention weights for TC and DM. Shape: [B*N, T] each."""
        B,N,T,_=x_dyn.shape
        tc=x_dyn[...,0:1].reshape(B*N,T,1); dm=x_dyn[...,1:2].reshape(B*N,T,1)
        _,w_tc=self.pool_tc(self.rnn_tc(tc)[0])
        _,w_dm=self.pool_dm(self.rnn_dm(dm)[0])
        return w_tc.detach(), w_dm.detach()   # [B*N, T]

# ── DATA LOADING ──────────────────────────────────────────────────────────────
def resolve_lon(df):
    for c in ['Longtitude','Longitude']:
        if c in df.columns: return c
    raise ValueError

def get_static_cols(df):
    lon=resolve_lon(df)
    cands=[  'Latitude', lon, 'Area Type','Dist_km','Avg_House_Price',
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
lon_col=resolve_lon(df); sc=get_static_cols(df)

months=sorted(df['month'].unique().tolist())
tr_m=set(months[:6]); va_m=set(months[6:9]); te_m=set(months[9:])
tr_idx=df.index[df['month'].isin(tr_m)].to_numpy()
va_idx=df.index[df['month'].isin(va_m)].to_numpy()
te_idx=df.index[df['month'].isin(te_m)].to_numpy()

# Raw sequences
tc_raw=np.stack([to_fixed(v,MAX_FIXED_LEN) for v in df['Traffic Congestion']])
dm_raw=np.stack([to_fixed(v,MAX_FIXED_LEN) for v in df['Demand']])
tc_sc_fit=StandardScaler().fit(tc_raw[tr_idx].reshape(-1,1))
dm_sc_fit=StandardScaler().fit(dm_raw[tr_idx].reshape(-1,1))
tc_s=tc_sc_fit.transform(tc_raw.reshape(-1,1)).reshape(tc_raw.shape).astype(np.float32)
dm_s=dm_sc_fit.transform(dm_raw.reshape(-1,1)).reshape(dm_raw.shape).astype(np.float32)

static_raw=df[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
st_sc_fit=StandardScaler().fit(static_raw[tr_idx])
static_s=st_sc_fit.transform(static_raw).astype(np.float32)

# Panel layout
grid_info=df[['Grid ID','Latitude',lon_col]].drop_duplicates('Grid ID').sort_values('Grid ID').reset_index(drop=True)
gmap={g:i for i,g in enumerate(grid_info['Grid ID'])}
mmap={m:i for i,m in enumerate(months)}
N_g=len(gmap); D=len(sc); M=len(months)

# Spatial neighbor index
coords=grid_info[['Latitude',lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
_,neigh=NearestNeighbors(n_neighbors=min(K_NEIGHBORS+1,N_g)).fit(coords).kneighbors(coords)
A=np.zeros((N_g,N_g),dtype=np.float32)
for i,ns in enumerate(neigh):
    for j in ns[1:]: A[i,j]=A[j,i]=1.
max_deg=max((A[i]>0).sum()+1 for i in range(N_g))
ni_np=np.full((N_g,max_deg),-1,dtype=np.int64)
for i in range(N_g): nb=[i]+list(np.where(A[i]>0)[0]); ni_np[i,:len(nb)]=nb
ni_t=torch.tensor(ni_np,device=DEVICE)

# Vectorised panel index arrays
m_all=np.array([mmap[r['month']] for _,r in df.iterrows()],dtype=np.int64)
n_all=np.array([gmap[r['Grid ID']] for _,r in df.iterrows()],dtype=np.int64)

# Load checkpoint and find T_EFF
ckpt=torch.load(CKPT_PATH,map_location=DEVICE,weights_only=False)
p=ckpt['params']; T_EFF=int(p['fixed_len']); THRESHOLD=float(ckpt['threshold'])
print(f'T_EFF={T_EFF}  threshold={THRESHOLD}')

# Build clean base panel tensors (used as template for SHAP perturbations)
def build_clean_panel():
    Xd=np.zeros((M,N_g,T_EFF,2),dtype=np.float32)
    Xs=np.zeros((M,N_g,D),dtype=np.float32)
    y_panel=np.full((M,N_g),-1,dtype=np.int64)
    Xd[m_all,n_all,:,0]=tc_s[:,:T_EFF]
    Xd[m_all,n_all,:,1]=dm_s[:,:T_EFF]
    Xs[m_all,n_all]=static_s
    y_panel[m_all,n_all]=df[BIN_COL].values.astype(np.int64)
    return (torch.tensor(Xd,device=DEVICE),
            torch.tensor(Xs,device=DEVICE),
            torch.tensor(y_panel,device=DEVICE))

print('Building panel...')
Xd_base, Xs_base, y_panel_t = build_clean_panel()

te_mask_np=np.zeros((M,N_g),dtype=bool)
te_mask_np[m_all[te_idx],n_all[te_idx]]=True
te_mask_t=torch.tensor(te_mask_np,device=DEVICE)

# ── LOAD MODEL ────────────────────────────────────────────────────────────────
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

# ── FEATURE NAMES ─────────────────────────────────────────────────────────────
FEAT_TC   = [f'TC_{t}'  for t in range(T_EFF)]  # 0..31
FEAT_DM   = [f'DM_{t}'  for t in range(T_EFF)]  # 0..31
FEAT_STAT = sc                                    # 13 static
FEATURE_NAMES = FEAT_TC + FEAT_DM + FEAT_STAT
F_TC   = len(FEAT_TC)    # 32
F_DM   = len(FEAT_DM)    # 32
F_STAT = len(FEAT_STAT)  # 13
F_TOTAL= len(FEATURE_NAMES)  # 77
print(f'Feature dim: {F_TOTAL}  (TC:{F_TC}, DM:{F_DM}, Static:{F_STAT})')

# ── SELECT TEST SAMPLES ───────────────────────────────────────────────────────
# Collect (m_idx, n_idx, flat_features, label) for all test samples
print('Collecting test samples...')
test_samples = []
for row_i in te_idx:
    row=df.iloc[row_i]
    m_i=mmap[row['month']]; n_i=gmap[row['Grid ID']]
    tc_feat = tc_s[row_i, :T_EFF]               # [T_EFF]
    dm_feat = dm_s[row_i, :T_EFF]               # [T_EFF]
    st_feat = static_s[row_i]                   # [D]
    flat    = np.concatenate([tc_feat, dm_feat, st_feat]).astype(np.float32)  # [77]
    label   = int(df[BIN_COL].iloc[row_i])
    test_samples.append((m_i, n_i, flat, label, int(row_i)))

# Stratified selection: EXP_PER_CLASS per class
samples_c0=[s for s in test_samples if s[3]==0]
samples_c1=[s for s in test_samples if s[3]==1]
exp_c0=rng.choice(len(samples_c0), min(EXP_PER_CLASS,len(samples_c0)), replace=False)
exp_c1=rng.choice(len(samples_c1), min(EXP_PER_CLASS,len(samples_c1)), replace=False)
explain_set=[samples_c0[i] for i in exp_c0]+[samples_c1[i] for i in exp_c1]

# Background: stratified subset from test set (separate from explain set)
bg_c0=rng.choice(len(samples_c0), min(BG_PER_CLASS,len(samples_c0)), replace=False)
bg_c1=rng.choice(len(samples_c1), min(BG_PER_CLASS,len(samples_c1)), replace=False)
bg_set=[samples_c0[i] for i in bg_c0]+[samples_c1[i] for i in bg_c1]
background_flat=np.stack([s[2] for s in bg_set])  # [BG, 77]

print(f'Explain set: {len(explain_set)} samples  '
      f'(c0={len(exp_c0)}, c1={len(exp_c1)})')
print(f'Background:  {len(bg_set)} samples')

# ── SHAP WRAPPER ──────────────────────────────────────────────────────────────
def make_node_predictor(m_idx: int, n_idx: int):
    """
    Return a callable f(X_flat) -> prob_class1 for target node (m_idx, n_idx).
    X_flat: [B, 77]  -- each row is a perturbed version of the node's features.
    For each row, replace node (m_idx, n_idx) in the base panel and run inference.
    """
    def predict(X_flat: np.ndarray) -> np.ndarray:
        X_flat = np.asarray(X_flat, dtype=np.float32)
        B = X_flat.shape[0]
        probs = np.zeros(B, dtype=np.float32)
        with torch.no_grad():
            for b in range(B):
                Xd = Xd_base.clone()
                Xs = Xs_base.clone()
                tc_f = torch.tensor(X_flat[b, :F_TC],         device=DEVICE)
                dm_f = torch.tensor(X_flat[b, F_TC:F_TC+F_DM], device=DEVICE)
                st_f = torch.tensor(X_flat[b, F_TC+F_DM:],    device=DEVICE)
                Xd[m_idx, n_idx, :, 0] = tc_f
                Xd[m_idx, n_idx, :, 1] = dm_f
                Xs[m_idx, n_idx]        = st_f
                logits = model(Xd, Xs, ni_t)           # [M, N, 2]
                prob   = torch.softmax(logits,-1)[m_idx, n_idx, 1].item()
                probs[b] = prob
        return probs
    return predict

# ── RECENCY ATTENTION HELPER ──────────────────────────────────────────────────
@torch.no_grad()
def get_recency_attn(m_idx, n_idx):
    """Return average of TC and DM recency attention for one node. Shape: [T_EFF]"""
    w_tc, w_dm = model.get_attn_weights(Xd_base, Xs_base, ni_t)
    # w_tc, w_dm: [M*N, T_EFF]  (flattened over B*N)
    flat_idx = m_idx * N_g + n_idx
    attn_tc = w_tc[flat_idx].cpu().numpy()  # [T_EFF]
    attn_dm = w_dm[flat_idx].cpu().numpy()  # [T_EFF]
    return (attn_tc + attn_dm) / 2.0

def spearman(a, b):
    a_r=a.argsort().argsort().astype(np.float64)
    b_r=b.argsort().argsort().astype(np.float64)
    a_r=(a_r-a_r.mean())/(a_r.std()+1e-12)
    b_r=(b_r-b_r.mean())/(b_r.std()+1e-12)
    return float((a_r*b_r).mean())

# ── RUN SHAP ──────────────────────────────────────────────────────────────────
print(f'\nRunning SHAP for {len(explain_set)} samples...')
all_shap   = np.zeros((len(explain_set), F_TOTAL), dtype=np.float32)
all_labels = np.zeros(len(explain_set), dtype=np.int64)
all_attn_corr = np.zeros(len(explain_set), dtype=np.float64)

for i,(m_idx, n_idx, flat, label, row_i) in enumerate(explain_set):
    print(f'  [{i+1}/{len(explain_set)}] row={row_i} m={m_idx} n={n_idx} label={label}',
          flush=True)
    predictor = make_node_predictor(m_idx, n_idx)
    explainer = shap.PermutationExplainer(predictor, background_flat,
                                          feature_names=FEATURE_NAMES)
    sv = explainer(flat.reshape(1,-1))          # shap.Explanation
    all_shap[i]   = sv.values[0]
    all_labels[i] = label

    # Recency attention vs SHAP time alignment
    attn = get_recency_attn(m_idx, n_idx)   # [T_EFF]
    shap_time = (np.abs(all_shap[i, :F_TC]) +
                 np.abs(all_shap[i, F_TC:F_TC+F_DM]))   # [T_EFF]
    all_attn_corr[i] = spearman(shap_time, attn)

# Save raw SHAP values
np.save(OUT_DIR/'shap_values_raw.npy', all_shap)
np.save(OUT_DIR/'shap_labels.npy', all_labels)
print(f'Raw SHAP saved.')

# ── ANALYSIS & PLOTS ──────────────────────────────────────────────────────────
sns.set_theme(style='whitegrid', font='sans-serif')
plt.rcParams.update({
    'savefig.dpi': 200, 'figure.dpi': 100,
    'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12,
    'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'axes.linewidth': 1.1, 'figure.autolayout': True,
})

# ── 1. Global mean |SHAP| ─────────────────────────────────────────────────────
mean_abs = np.abs(all_shap).mean(axis=0)  # [77]
df_global = pd.DataFrame({'feature': FEATURE_NAMES, 'mean_abs_shap': mean_abs})
df_global = df_global.sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
df_global.to_csv(OUT_DIR/'global_mean_abs_shap.csv', index=False)
print('\nTop 15 features:')
print(df_global.head(15).to_string(index=False))

fig,ax=plt.subplots(figsize=(8,6))
top30=min(30,F_TOTAL); sub=df_global.head(top30)
ax.barh(sub['feature'][::-1], sub['mean_abs_shap'][::-1], color='#5B9BD5')
ax.set_xlabel('mean |SHAP value|')
ax.set_title(f'Global Feature Importance (Top {top30}) — DRAG-Net')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.savefig(OUT_DIR/'global_mean_abs_shap.png', bbox_inches='tight')
plt.close(); print('Saved: global_mean_abs_shap.png')

# ── 2. Grouped SHAP ──────────────────────────────────────────────────────────
tc_sum  = np.abs(all_shap[:, :F_TC]).sum(axis=1).mean()
dm_sum  = np.abs(all_shap[:, F_TC:F_TC+F_DM]).sum(axis=1).mean()
st_sums = {name: np.abs(all_shap[:, F_TC+F_DM+j]).mean()
           for j,name in enumerate(FEAT_STAT)}

group_data = [('TC (all timesteps)', tc_sum), ('DM (all timesteps)', dm_sum)]
group_data += [(name, v) for name,v in st_sums.items()]
df_group = pd.DataFrame(group_data, columns=['group','mean_abs_shap'])
df_group['percentage'] = df_group['mean_abs_shap'] / df_group['mean_abs_shap'].sum()
df_group = df_group.sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
df_group.to_csv(OUT_DIR/'grouped_shap.csv', index=False)

fig,ax=plt.subplots(figsize=(7,5))
df_plot=df_group.sort_values('mean_abs_shap', ascending=True)
ax.barh(df_plot['group'], df_plot['mean_abs_shap'],
        color=sns.color_palette('Blues_d', len(df_plot)))
ax.set_xlabel('mean |SHAP value|')
ax.set_title('Grouped Feature Importance — DRAG-Net')
xmax=df_plot['mean_abs_shap'].max(); ax.set_xlim(0, xmax*1.2)
for _, row in df_plot.iterrows():
    ax.text(row['mean_abs_shap']+xmax*0.01, row['group'],
            f"{row['percentage']*100:.1f}%", va='center', fontsize=10)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.savefig(OUT_DIR/'grouped_shap.png', bbox_inches='tight')
plt.close(); print('Saved: grouped_shap.png')

# ── 3. Time-aggregated SHAP ───────────────────────────────────────────────────
tc_time = np.abs(all_shap[:, :F_TC]).mean(axis=0)         # [T_EFF]
dm_time = np.abs(all_shap[:, F_TC:F_TC+F_DM]).mean(axis=0)
total_time = tc_time + dm_time
df_time = pd.DataFrame({'timestep': np.arange(T_EFF),
                         'mean_abs_TC': tc_time,
                         'mean_abs_DM': dm_time,
                         'mean_abs_total': total_time})
df_time.to_csv(OUT_DIR/'time_aggregated_shap.csv', index=False)

fig,ax=plt.subplots(figsize=(9,4))
t=np.arange(T_EFF)
ax.plot(t, total_time, marker='o', color='#5B9BD5', lw=2, label='TC+DM')
ax.fill_between(t, tc_time, alpha=0.35, color='#E07B54', label='TC')
ax.fill_between(t, dm_time, alpha=0.35, color='#55A868', label='DM')
top3=np.argsort(-total_time)[:3]
for idx in top3:
    ax.annotate(f't={idx}\n{total_time[idx]:.3f}',
                xy=(idx,total_time[idx]), xytext=(0,12),
                textcoords='offset points', ha='center', va='bottom',
                arrowprops=dict(arrowstyle='-',lw=1), fontsize=9)
ax.set_xlabel('Timestep t'); ax.set_ylabel('mean |SHAP value|')
ax.set_title('Time-aggregated Feature Importance — DRAG-Net')
ax.legend(fontsize=10)
ax.grid(True, axis='y', ls='--', alpha=0.4)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.savefig(OUT_DIR/'time_aggregated_shap.png', bbox_inches='tight')
plt.close(); print('Saved: time_aggregated_shap.png')

# ── 4. Class-conditional SHAP ────────────────────────────────────────────────
mask_c1=(all_labels==1); mask_c0=(all_labels==0)
mean_c1=np.abs(all_shap[mask_c1]).mean(axis=0) if mask_c1.sum()>0 else np.zeros(F_TOTAL)
mean_c0=np.abs(all_shap[mask_c0]).mean(axis=0) if mask_c0.sum()>0 else np.zeros(F_TOTAL)
df_cc=pd.DataFrame({'feature':FEATURE_NAMES,'congested':mean_c1,'non_congested':mean_c0})
df_cc['diff']=df_cc['congested']-df_cc['non_congested']
df_cc=df_cc.sort_values('congested', ascending=False).reset_index(drop=True)
df_cc.to_csv(OUT_DIR/'class_conditional_shap.csv', index=False)

top20=df_cc.head(20)
x_idx=np.arange(len(top20)); w=0.35
fig,ax=plt.subplots(figsize=(10,5))
ax.bar(x_idx-w/2, top20['congested'],    width=w, label='Congested (c=1)',     color='#E07B54', alpha=0.85)
ax.bar(x_idx+w/2, top20['non_congested'],width=w, label='Non-congested (c=0)', color='#5B9BD5', alpha=0.85)
ax.set_xticks(x_idx); ax.set_xticklabels(top20['feature'], rotation=45, ha='right', fontsize=9)
ax.set_ylabel('mean |SHAP value|')
ax.set_title('Class-conditional Feature Importance (Top 20) — DRAG-Net')
ax.legend(); ax.grid(True, axis='y', ls='--', alpha=0.4)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.savefig(OUT_DIR/'class_conditional_shap.png', bbox_inches='tight')
plt.close(); print('Saved: class_conditional_shap.png')

# ── 5. Recency Attention vs SHAP alignment ───────────────────────────────────
df_corr=pd.DataFrame({'label':all_labels,'attn_shap_spearman':all_attn_corr})
df_corr.to_csv(OUT_DIR/'attention_shap_corr.csv', index=False)
mean_r=all_attn_corr.mean(); med_r=np.median(all_attn_corr)
print(f'\nAttention–SHAP Spearman: mean={mean_r:.4f} median={med_r:.4f}')

fig,ax=plt.subplots(figsize=(6,4))
sns.histplot(all_attn_corr, bins=15, kde=False, ax=ax,
             color='#5B9BD5', edgecolor='black', linewidth=0.8)
ax.axvline(mean_r, color='tab:red',  ls='--', lw=1.8, label=f'mean={mean_r:.3f}')
ax.axvline(med_r,  color='tab:orange',ls=':',  lw=1.8, label=f'median={med_r:.3f}')
ax.set_xlabel('Spearman(RecencyAttn, SHAP_time)')
ax.set_ylabel('Count')
ax.set_title('Recency Attention – SHAP Temporal Alignment')
ax.legend(); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.savefig(OUT_DIR/'attention_shap_corr.png', bbox_inches='tight')
plt.close(); print('Saved: attention_shap_corr.png')

# ── 6. Recency Attention heatmap (test samples) ───────────────────────────────
attn_matrix = np.zeros((len(explain_set), T_EFF), dtype=np.float32)
for i,(m_idx,n_idx,_,_,_) in enumerate(explain_set):
    attn_matrix[i] = get_recency_attn(m_idx, n_idx)

fig,ax=plt.subplots(figsize=(12,4))
im=ax.imshow(attn_matrix, aspect='auto', cmap='Blues', interpolation='nearest')
ax.set_xlabel('Timestep t'); ax.set_ylabel('Sample index')
ax.set_title('Recency Attention Weights (test samples) — DRAG-Net')
ax.set_xticks(np.arange(0,T_EFF,4))
plt.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(OUT_DIR/'recency_attn_heatmap.png', bbox_inches='tight')
plt.close(); print('Saved: recency_attn_heatmap.png')

print(f'\nAll outputs saved to: {OUT_DIR}')
