# -*- coding: utf-8 -*-
"""
Step 1 — Train AGG-DGRU with Recency-biased Attention (time split),
          save checkpoint + loss curves.
Step 2 — Run full robustness evaluation (missing_data / gaussian_noise /
          point_outliers) for all 4 models, using the freshly trained
          Recency checkpoint for AGG-DGRU.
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
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, classification_report, confusion_matrix,
)

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
CSV_PATH  = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
TRAIN_DIR = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_agg_improved_v2'
ROB_DIR   = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness'
RECENCY_CKPT = str(Path(TRAIN_DIR) / 'agg_dgru_recency_best.pt')

# Other model checkpoints (unchanged)
CKPT_STGCN   = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_stgcn_250/best_stgcn_binary.pt'
CKPT_GAT     = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_gat_250/best_gat_binary.pt'
CKPT_DUALRNN = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn/dual_rnn_server_val_f1_macro_1.0000.pt'

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED = 42
MAX_EPOCHS  = 300
PATIENCE    = 50
K_NEIGHBORS = 8
MAX_FIXED_LEN = 64

BEST_PARAMS = dict(
    d_model=128, rnn_type='lstm', hidden_size=64,
    num_layers=2, bidirectional=True, fixed_len=32,
    nhead=2, num_spatial_layers=2, dim_feedforward=192,
    dropout=0.17569616354472614,
    lr=0.0018146075082838495,
    weight_decay=3.670129882717633e-05,
    focal_gamma=1.288650461458149,
)

LABEL_MAP = {0:0, 1:1, 2:1}
LAT_COL   = 'Latitude'; LON_CANDS = ['Longtitude','Longitude']
GRID_COL  = 'Grid ID';  MONTH_COL = 'month'; LABEL_COL = 'label'
SEQ_TC    = 'Traffic Congestion'; SEQ_DM = 'Demand'
BIN_COL   = '_binary_label'

# Robustness sweep levels
MISSING_RATES = [0.0, 0.1, 0.2, 0.3, 0.5]
NOISE_SIGMAS  = [0.0, 0.5, 1.0, 2.0, 3.0]
OUTLIER_RATES = [0.0, 0.05, 0.10, 0.20, 0.30]
OUTLIER_MAG   = 5.0
N_SEEDS       = 5

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(ROB_DIR,   exist_ok=True)
print(f'Device: {DEVICE}')

# ── seed / utils ──────────────────────────────────────────────────────────────
def set_seed(s=RANDOM_SEED):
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
             'month_sin','month_cos','Avg_Temp','Avg_Wind_km_h',
             'Avg_Humidity_%','Avg_Visibility_km','Avg_Cloud_%','Avg_Shortwave_W_m2']
    return [c for c in cands if c in df.columns]

def parse_list(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try:
        p = ast.literal_eval(str(v))
        return p if isinstance(p, (list,tuple)) else []
    except: return []

def to_fixed(v, L):
    arr = [float(x) for x in parse_list(v)]
    return np.asarray(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)), dtype=np.float32)

def load_df():
    df = pd.read_csv(CSV_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BIN_COL, SEQ_TC, SEQ_DM]).copy().reset_index(drop=True)
    df[BIN_COL] = df[BIN_COL].astype(int)
    return df

def tune_threshold(prob_pos, y_true):
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true, (prob_pos>=th).astype(int), average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

def compute_metrics(y_true, y_pred):
    yt, yp = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return dict(
        f1_macro    = f1_score(yt, yp, average='macro', zero_division=0),
        f1_0        = f1_score(yt, yp, pos_label=0, zero_division=0),
        f1_1        = f1_score(yt, yp, pos_label=1, zero_division=0),
        prec_0      = precision_score(yt, yp, pos_label=0, zero_division=0),
        rec_0       = recall_score(yt, yp, pos_label=0, zero_division=0),
        balanced_acc= balanced_accuracy_score(yt, yp),
        acc         = accuracy_score(yt, yp),
    )

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL COMPONENTS (shared by training and robustness)
# ═══════════════════════════════════════════════════════════════════════════════
class TemporalAttnPool(nn.Module):
    def __init__(self,d):
        super().__init__(); self.s=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(self,x): w=torch.softmax(self.s(x).squeeze(-1),1); return (x*w.unsqueeze(-1)).sum(1),w

class RecencyBiasedAttnPool(nn.Module):
    """Single-layer scorer + learnable recency bias (biases attention toward recent steps)."""
    def __init__(self, d):
        super().__init__()
        self.score     = nn.Linear(d, 1)
        self.log_decay = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        T    = x.shape[1]
        pos  = torch.arange(T, device=x.device).float() / T   # 0→1, recent=large
        base = self.score(x).squeeze(-1)                        # [B, T]
        bias = torch.sigmoid(self.log_decay) * pos.unsqueeze(0)
        w    = torch.softmax(base + bias, dim=1)
        return (x * w.unsqueeze(-1)).sum(1), w

class GatedSpatialBlock(nn.Module):
    def __init__(self, d, nhead, ff, drop):
        super().__init__()
        hd = d // nhead; self.nhead=nhead; self.hd=hd; self.scale=hd**-.5
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d); self.v=nn.Linear(d,d); self.o=nn.Linear(d,d)
        self.dr=nn.Dropout(drop)
        self.gate=nn.Sequential(nn.Linear(d*2,d),nn.Sigmoid()); self.d1=nn.Dropout(drop)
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
    """AGG-DGRU with Recency-biased temporal attention pooling."""
    def __init__(self, num_nodes, static_dim, rnn_type='lstm', hidden_size=64,
                 num_layers=2, bidirectional=True, d_model=128, nhead=2,
                 num_spatial_layers=2, dim_feedforward=192, dropout=0.1, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type.lower()=='lstm' else nn.GRU
        rod  = hidden_size*(2 if bidirectional else 1)
        kw   = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                    dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)
        self.pool_tc = RecencyBiasedAttnPool(rod)    # KEY CHANGE
        self.pool_dm = RecencyBiasedAttnPool(rod)    # KEY CHANGE
        self.static_encoder = nn.Sequential(
            nn.LayerNorm(static_dim), nn.Linear(static_dim, rod), nn.GELU(), nn.Dropout(dropout))
        self.cross_modal_gate = nn.Sequential(nn.Linear(rod*3, rod), nn.Sigmoid())
        self.fusion_proj = nn.Sequential(
            nn.LayerNorm(rod*2), nn.Linear(rod*2, d_model), nn.GELU(), nn.Dropout(dropout))
        self.spatial_blocks = nn.ModuleList([
            GatedSpatialBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))
    def forward(self, x_dyn, x_static, ni):
        B,N,T,_ = x_dyn.shape
        tc=x_dyn[...,0:1].reshape(B*N,T,1); dm=x_dyn[...,1:2].reshape(B*N,T,1)
        st=x_static.reshape(B*N,-1)
        e_tc,_=self.pool_tc(self.rnn_tc(tc)[0]); e_dm,_=self.pool_dm(self.rnn_dm(dm)[0])
        e_st=self.static_encoder(st)
        gate=self.cross_modal_gate(torch.cat([e_tc,e_dm,e_st],-1))
        fused=self.fusion_proj(torch.cat([gate*e_tc+(1-gate)*e_dm,e_st],-1))
        nr=fused.reshape(B,N,-1)
        for b in self.spatial_blocks: nr=b(nr,ni)
        return self.classifier(nr)

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer('weight', weight)
        self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        return ((1.-torch.exp(-ce))**self.gamma * ce).mean()

# ═══════════════════════════════════════════════════════════════════════════════
# DATA PREPARATION (shared)
# ═══════════════════════════════════════════════════════════════════════════════
print('\nLoading and preparing data...')
df = load_df()
sc = get_static_cols(df)
lon_col = resolve_lon(df)
print(f'Rows: {len(df)}  static cols: {len(sc)}')

# Time split: months 1-6 train, 7-9 val, 10-12 test
months = sorted(df[MONTH_COL].unique().tolist())
tr_m = set(months[:6]); va_m = set(months[6:9]); te_m = set(months[9:])
tr_idx = df.index[df[MONTH_COL].isin(tr_m)].to_numpy()
va_idx = df.index[df[MONTH_COL].isin(va_m)].to_numpy()
te_idx = df.index[df[MONTH_COL].isin(te_m)].to_numpy()
print(f'Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')

# Scalers (fit on train)
static_raw = df[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
static_scaler = StandardScaler().fit(static_raw[tr_idx])
static_sc     = static_scaler.transform(static_raw).astype(np.float32)

tc_raw = np.stack([to_fixed(v, MAX_FIXED_LEN) for v in df[SEQ_TC]])
dm_raw = np.stack([to_fixed(v, MAX_FIXED_LEN) for v in df[SEQ_DM]])
tc_scaler = StandardScaler().fit(tc_raw[tr_idx].reshape(-1,1))
dm_scaler = StandardScaler().fit(dm_raw[tr_idx].reshape(-1,1))
tc_sc = tc_scaler.transform(tc_raw.reshape(-1,1)).reshape(tc_raw.shape).astype(np.float32)
dm_sc = dm_scaler.transform(dm_raw.reshape(-1,1)).reshape(dm_raw.shape).astype(np.float32)

# Panel layout
grid_info = df[[GRID_COL,LAT_COL,lon_col]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
grid_ids  = grid_info[GRID_COL].tolist()
gmap = {g:i for i,g in enumerate(grid_ids)}
mmap = {m:i for i,m in enumerate(months)}
N, D, M = len(grid_ids), len(sc), len(months)
T_EFF   = int(BEST_PARAMS['fixed_len'])

X_dyn_np    = np.zeros((M,N,MAX_FIXED_LEN,2), dtype=np.float32)
X_static_np = np.zeros((M,N,D),               dtype=np.float32)
y_np        = np.full( (M,N), -1,             dtype=np.int64)
tr_mask_np  = np.zeros((M,N), dtype=bool)
va_mask_np  = np.zeros((M,N), dtype=bool)
te_mask_np  = np.zeros((M,N), dtype=bool)
tr_set = set(tr_idx.tolist()); va_set = set(va_idx.tolist()); te_set = set(te_idx.tolist())

for ri, row in df.iterrows():
    m, n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
    X_dyn_np[m,n,:,0] = tc_sc[ri]; X_dyn_np[m,n,:,1] = dm_sc[ri]
    X_static_np[m,n]  = static_sc[ri]; y_np[m,n] = int(row[BIN_COL])
    if ri in tr_set:   tr_mask_np[m,n] = True
    elif ri in va_set: va_mask_np[m,n] = True
    elif ri in te_set: te_mask_np[m,n] = True

# Spatial graph (k-NN)
coords = grid_info[[LAT_COL,lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
k_eff  = min(K_NEIGHBORS+1, N)
_, neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
A = np.zeros((N,N), dtype=np.float32)
for i,ns in enumerate(neigh):
    for j in ns[1:]: A[i,j]=A[j,i]=1.
max_deg = max((A[i]>0).sum()+1 for i in range(N))
ni_np = np.full((N,max_deg),-1,dtype=np.int64)
for i in range(N):
    nb=[i]+[j for j in np.where(A[i]>0)[0].tolist()]
    ni_np[i,:len(nb)] = nb

# Degree-normalised adjacency for STGCN
deg    = A.sum(axis=1,keepdims=True).clip(min=1.)
A_norm = (A/deg).astype(np.float32)

# To tensors
X_dyn    = torch.tensor(X_dyn_np,    device=DEVICE)
X_static = torch.tensor(X_static_np, device=DEVICE)
y_t      = torch.tensor(y_np,        device=DEVICE)
ni_t     = torch.tensor(ni_np,       device=DEVICE)
tr_mask  = torch.tensor(tr_mask_np,  device=DEVICE)
va_mask  = torch.tensor(va_mask_np,  device=DEVICE)
te_mask  = torch.tensor(te_mask_np,  device=DEVICE)
A_norm_t = torch.tensor(A_norm,      device=DEVICE)

# Train-months panel (for training loop)
TR_M     = [i for i,m in enumerate(months) if m in tr_m]
Xd_tr    = X_dyn[TR_M, :, :T_EFF, :]
Xs_tr    = X_static[TR_M]
y_tr     = y_t[TR_M]
tr_mask_tr = tr_mask[TR_M]
Xd_eff   = X_dyn[:, :, :T_EFF, :]

print(f'Panel: M={M}, N={N}, D={D}, T_eff={T_EFF}')
print(f'Train: {int(tr_mask.sum())}  Val: {int(va_mask.sum())}  Test: {int(te_mask.sum())}')

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: TRAIN RECENCY-BIASED AGG-DGRU
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('STEP 1 — Training AGG-DGRU with Recency-biased Attention')
print('='*70)
set_seed()

p = BEST_PARAMS
model = AGGDGRURecency(
    num_nodes=N, static_dim=D,
    rnn_type=p['rnn_type'], hidden_size=p['hidden_size'],
    num_layers=p['num_layers'], bidirectional=p['bidirectional'],
    d_model=p['d_model'], nhead=p['nhead'],
    num_spatial_layers=p['num_spatial_layers'],
    dim_feedforward=p['dim_feedforward'], dropout=p['dropout'],
).to(DEVICE)
n_params = sum(x.numel() for x in model.parameters() if x.requires_grad)
print(f'Model params: {n_params:,}')

cw   = np.bincount(y_tr[tr_mask_tr].cpu().numpy().astype(int), minlength=2).astype(np.float32)
cw   = torch.tensor(cw.sum()/(2.*np.maximum(cw,1.)), device=DEVICE)
crit = FocalLoss(weight=cw, gamma=p['focal_gamma'])
opt  = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
sched= torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=p['lr']*0.01)

best_score, best_epoch, best_state, best_th = -1., -1, None, 0.5
no_improve = 0
history = []   # for loss curves

for ep in range(1, MAX_EPOCHS+1):
    model.train(); opt.zero_grad()
    logits_tr = model(Xd_tr, Xs_tr, ni_t)
    yt_flat   = y_tr[tr_mask_tr].reshape(-1)
    lt_flat   = logits_tr[tr_mask_tr].reshape(-1, 2)
    loss      = crit(lt_flat, yt_flat)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    opt.step(); sched.step()

    model.eval()
    with torch.no_grad():
        logits_all = model(Xd_eff, X_static, ni_t)
        prob_all   = torch.softmax(logits_all, -1)[..., 1]
        p_va = prob_all[va_mask].cpu().numpy()
        y_va = y_t[va_mask].cpu().numpy()
        val_th, val_score = tune_threshold(p_va, y_va)
        # train metric
        p_tr2 = prob_all[tr_mask].cpu().numpy()
        y_tr2 = y_t[tr_mask].cpu().numpy()
        tr_pred = (p_tr2 >= val_th).astype(int)
        tr_f1   = f1_score(y_tr2, tr_pred, average='macro', zero_division=0)

    lr_now = opt.param_groups[0]['lr']
    history.append(dict(epoch=ep, train_loss=loss.item(), train_f1=tr_f1,
                        val_f1=val_score, lr=lr_now))

    if val_score > best_score:
        best_score, best_epoch, best_th, no_improve = val_score, ep, val_th, 0
        best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
    else:
        no_improve += 1

    if ep == 1 or ep % 10 == 0:
        print(f'  Ep {ep:03d} | loss={loss.item():.4f} | lr={lr_now:.2e} | '
              f'train_f1={tr_f1:.4f} | val_f1={val_score:.4f} (th={val_th:.3f}) | '
              f'ni={no_improve}/{PATIENCE}')
    if no_improve >= PATIENCE:
        print(f'  Early stopping @ epoch {ep}. Best epoch {best_epoch}, val_f1={best_score:.4f}')
        break

# Evaluate on test
model.load_state_dict(best_state); model.eval()
with torch.no_grad():
    logits_all = model(Xd_eff, X_static, ni_t)
    prob_all   = torch.softmax(logits_all, -1)[..., 1]
    p_te = prob_all[te_mask].cpu().numpy()
    y_te = y_t[te_mask].cpu().numpy()

pred_te = (p_te >= best_th).astype(int)
m_test  = compute_metrics(y_te, pred_te)
cm_test = confusion_matrix(y_te, pred_te, labels=[0,1])

print(f'\nBest epoch: {best_epoch}  threshold: {best_th:.3f}')
print(f'Val  F1_macro: {best_score:.4f}')
print(f'Test metrics: {m_test}')
print(f'Test confusion matrix:\n{cm_test}')
print('\nTest classification report:')
print(classification_report(y_te, pred_te, digits=4, zero_division=0))

# Save checkpoint
torch.save({
    'model_state_dict': best_state,
    'params': p,
    'static_cols': sc,
    'label_map': LABEL_MAP,
    'threshold': best_th,
    'best_epoch': best_epoch,
    'best_val_f1': best_score,
    'test_metrics': m_test,
    'model_class': 'AGGDGRURecency',
}, RECENCY_CKPT)
print(f'\nCheckpoint saved: {RECENCY_CKPT}')

# ── Loss curves ───────────────────────────────────────────────────────────────
hist_df = pd.DataFrame(history)
hist_df.to_csv(Path(TRAIN_DIR)/'recency_training_history.csv', index=False)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
fig.suptitle('AGG-DGRU Recency-biased Attention — Training Curves', fontsize=13, fontweight='bold')

axes[0].plot(hist_df['epoch'], hist_df['train_loss'], color='#E07B54', lw=1.8)
axes[0].set_title('Training Loss'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Focal Loss')
axes[0].axvline(best_epoch, color='gray', ls='--', lw=1, label=f'Best ep={best_epoch}')
axes[0].legend(fontsize=9)

axes[1].plot(hist_df['epoch'], hist_df['train_f1'], color='#4C72B0', lw=1.8, label='Train F1-macro')
axes[1].plot(hist_df['epoch'], hist_df['val_f1'],   color='#E07B54', lw=1.8, ls='--', label='Val F1-macro')
axes[1].axvline(best_epoch, color='gray', ls='--', lw=1)
axes[1].axhline(best_score, color='#E07B54', ls=':', lw=1, alpha=0.6)
axes[1].set_title('Macro F1'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('F1-macro')
axes[1].legend(fontsize=9)

axes[2].plot(hist_df['epoch'], hist_df['lr'], color='#55A868', lw=1.8)
axes[2].set_title('Learning Rate (Cosine)'); axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('LR')

# Add test result annotation
fig.text(0.5, -0.02,
    f'Test: Acc={m_test["acc"]:.4f}  F1_macro={m_test["f1_macro"]:.4f}  '
    f'F1_c0={m_test["f1_0"]:.4f}  Prec_c0={m_test["prec_0"]:.4f}  Rec_c0={m_test["rec_0"]:.4f}',
    ha='center', fontsize=10, color='#333333')

for ax in axes:
    ax.grid(True, alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.tight_layout()
curve_path = str(Path(TRAIN_DIR)/'recency_training_curves.png')
fig.savefig(curve_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'Loss curves saved: {curve_path}')

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: ROBUSTNESS EVALUATION (all 4 models)
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('STEP 2 — Robustness Evaluation (4 models)')
print('='*70)

# ── Additional model classes needed for STGCN / GAT / DualRNN ────────────────
class GraphConv(nn.Module):
    def __init__(self,ic,oc): super().__init__(); self.linear=nn.Linear(ic,oc)
    def forward(self,x,A): return self.linear(torch.einsum('ij,bjtc->bitc',A,x))

class TemporalConv(nn.Module):
    def __init__(self,ic,oc,k=3):
        super().__init__(); self.conv=nn.Conv2d(ic,oc,(1,k),padding=(0,k//2))
    def forward(self,x): return self.conv(x.permute(0,3,1,2)).permute(0,2,3,1)

class STGCNBlock(nn.Module):
    def __init__(self,ic,hc,drop=0.3):
        super().__init__()
        self.tconv1=TemporalConv(ic,hc); self.gconv=GraphConv(hc,hc)
        self.tconv2=TemporalConv(hc,hc); self.norm=nn.LayerNorm(hc)
        self.dropout=nn.Dropout(drop)
        self.res_proj=nn.Linear(ic,hc) if ic!=hc else nn.Identity()
    def forward(self,x,A):
        res=self.res_proj(x)
        x=F.relu(self.tconv1(x)); x=F.relu(self.gconv(x,A))
        x=self.norm(self.tconv2(x)+res); x=F.relu(x); return self.dropout(x)

class STGCNBinaryClassifier(nn.Module):
    def __init__(self,dynamic_channels,static_dim,hidden_channels=64,static_hidden=32,num_blocks=2,dropout=0.3):
        super().__init__()
        blocks=[]; ic=dynamic_channels
        for _ in range(num_blocks): blocks.append(STGCNBlock(ic,hidden_channels,dropout)); ic=hidden_channels
        self.blocks=nn.ModuleList(blocks)
        self.static_mlp=nn.Sequential(nn.Linear(static_dim,static_hidden),nn.ReLU(),nn.Dropout(dropout))
        self.classifier=nn.Sequential(nn.Linear(hidden_channels+static_hidden,hidden_channels),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden_channels,2))
    def forward(self,x_dyn,x_static,A_norm):
        x=x_dyn
        for blk in self.blocks: x=blk(x,A_norm)
        return self.classifier(torch.cat([x.mean(2),self.static_mlp(x_static)],-1))

class GATBinaryClassifier(nn.Module):
    def __init__(self,in_channels,hidden_channels=64,heads=4,num_layers=2,dropout=0.3):
        super().__init__(); self.drop=dropout; self.convs=nn.ModuleList()
        self.convs.append(GATConv(in_channels,hidden_channels,heads=heads,concat=True,dropout=dropout,add_self_loops=True))
        for _ in range(num_layers-2):
            self.convs.append(GATConv(hidden_channels*heads,hidden_channels,heads=heads,concat=True,dropout=dropout,add_self_loops=True))
        self.out_conv=GATConv(hidden_channels*heads,2,heads=1,concat=False,dropout=dropout,add_self_loops=True)
    def forward(self,x,edge_index):
        for c in self.convs: x=F.dropout(x,p=self.drop,training=self.training); x=F.elu(c(x,edge_index))
        return self.out_conv(F.dropout(x,p=self.drop,training=self.training),edge_index)

class DualRNNClassifier(nn.Module):
    def __init__(self,rnn_type,hidden_size,num_layers,bidirectional,dropout,static_dim,mlp_hidden,num_classes=2):
        super().__init__()
        RNN=nn.LSTM if rnn_type=='lstm' else nn.GRU
        kw=dict(num_layers=num_layers,batch_first=True,bidirectional=bidirectional,dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1,hidden_size,**kw); self.rnn_dm=RNN(1,hidden_size,**kw)
        rod=hidden_size*(2 if bidirectional else 1)
        self.mlp=nn.Sequential(nn.Linear(rod*2+static_dim,mlp_hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(mlp_hidden,num_classes))
    def forward(self,tc,dm,st): return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:],self.rnn_dm(dm)[0][:,-1,:],st],1))

class UAMDataset(Dataset):
    def __init__(self,tc,dm,st,y):
        self.tc=torch.tensor(tc).unsqueeze(-1); self.dm=torch.tensor(dm).unsqueeze(-1)
        self.st=torch.tensor(st); self.y=torch.tensor(y).long()
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.tc[i],self.dm[i],self.st[i],self.y[i]

# ── Load all checkpoints ───────────────────────────────────────────────────────
print('\nLoading checkpoints...')

# AGG-DGRU (Recency) — already trained above, use in-memory best_state
agg_model = AGGDGRURecency(num_nodes=N, static_dim=D, **{k:v for k,v in p.items()
    if k not in ('fixed_len','lr','weight_decay','focal_gamma')}).to(DEVICE)
agg_model.load_state_dict(best_state); agg_model.eval()
T_agg = T_EFF
print('  AGG-DGRU (Recency) — from training above')

# STGCN
stgcn_ckpt = torch.load(CKPT_STGCN, map_location=DEVICE, weights_only=False)
stgcn_cfg  = stgcn_ckpt['config']; T_stgcn = stgcn_cfg['fixed_len']
stgcn_model= STGCNBinaryClassifier(2, D, stgcn_cfg['hidden_channels'],
    stgcn_cfg['static_hidden'], stgcn_cfg['num_blocks'], stgcn_cfg['dropout']).to(DEVICE)
stgcn_model.load_state_dict(stgcn_ckpt['model_state_dict']); stgcn_model.eval()
print(f'  STGCN loaded (T={T_stgcn})')

# GAT
gat_ckpt = torch.load(CKPT_GAT, map_location=DEVICE, weights_only=False)
gat_cfg  = gat_ckpt['config']
gat_model= GATBinaryClassifier(gat_cfg['in_channels'], gat_cfg['hidden_channels'],
    gat_cfg['heads'], gat_cfg['num_layers'], gat_cfg['dropout']).to(DEVICE)
gat_model.load_state_dict(gat_ckpt['model_state_dict']); gat_model.eval()
print('  GAT loaded')

# DualRNN
dual_ckpt   = torch.load(CKPT_DUALRNN, map_location=DEVICE, weights_only=False)
dual_p      = dual_ckpt['params']; dual_sc = dual_ckpt['static_cols']
dual_scaler = StandardScaler().fit(
    df.iloc[tr_idx][dual_sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values)
L_dual = dual_p['fixed_len']
dual_model  = DualRNNClassifier(dual_p['rnn_type'],dual_p['hidden_size'],dual_p['num_layers'],
    dual_p['bidirectional'],dual_p['dropout'],dual_scaler.n_features_in_,dual_p['mlp_hidden']).to(DEVICE)
dual_model.load_state_dict(dual_ckpt['model_state_dict']); dual_model.eval()
print('  DualRNN loaded')

# GAT helper: build row-level features
from sklearn.neighbors import NearestNeighbors as _NNS
def build_gat_x(tc_arr, dm_arr):
    L  = gat_cfg['fixed_len'] if 'fixed_len' in gat_cfg else MAX_FIXED_LEN
    st = static_scaler.transform(static_raw)
    tc = tc_arr[:, :L]; dm = dm_arr[:, :L]
    tc_s=np.stack([tc.mean(1),tc.std(1),tc.max(1),tc.sum(1)],1)
    dm_s=np.stack([dm.mean(1),dm.std(1),dm.max(1),dm.sum(1)],1)
    return np.concatenate([st, tc, dm, tc_s, dm_s], 1).astype(np.float32)

gat_x_clean = build_gat_x(tc_raw, dm_raw)
gat_sc_fit  = StandardScaler().fit(gat_x_clean[tr_idx])
gat_x_norm  = gat_sc_fit.transform(gat_x_clean).astype(np.float32)
gat_y       = torch.tensor(df[BIN_COL].values.astype(int), device=DEVICE)

# GAT edges
from torch_geometric.data import Data as _Data
edge_set = set()
for _, part in df.groupby(MONTH_COL, sort=False):
    coords_p = part[[LAT_COL, lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
    ids_p = part.index.to_numpy(); k2=min(K_NEIGHBORS+1,len(part))
    _, nb2 = NearestNeighbors(n_neighbors=k2).fit(coords_p).kneighbors(coords_p)
    for li,ns in enumerate(nb2):
        u=int(ids_p[li])
        for lj in ns[1:]: v=int(ids_p[lj]); edge_set.add((u,v)); edge_set.add((v,u))
sdf = df.sort_values([GRID_COL, MONTH_COL])
for _, part in sdf.groupby(GRID_COL, sort=False):
    ids2=part.index.tolist()
    for u2,v2 in zip(ids2[:-1],ids2[1:]): edge_set.add((int(u2),int(v2))); edge_set.add((int(v2),int(u2)))
gat_edge = torch.tensor(sorted(edge_set),dtype=torch.long,device=DEVICE).t().contiguous()

# ── Threshold tuning on val ────────────────────────────────────────────────────
print('\nTuning thresholds on val set...')
THRESHOLDS = {}

@torch.no_grad()
def panel_probs(mdl, extra, T_len, mask):
    Xd = X_dyn[:, :, :T_len, :]; Xs = X_static
    logits = mdl(Xd, Xs, extra)
    return torch.softmax(logits,-1)[...,1][mask].cpu().numpy()

for name, mdl, extra, T_len in [
    ('AGG-DGRU', agg_model,   ni_t,    T_agg),
    ('STGCN',    stgcn_model, A_norm_t, T_stgcn),
]:
    p_va = panel_probs(mdl, extra, T_len, va_mask); y_va2 = y_t[va_mask].cpu().numpy()
    p_te2= panel_probs(mdl, extra, T_len, te_mask); y_te2 = y_t[te_mask].cpu().numpy()
    th, _ = tune_threshold(p_va, y_va2)
    THRESHOLDS[name] = th
    m2 = compute_metrics(y_te2, (p_te2>=th).astype(int))
    print(f'  {name:<12} th={th:.3f}  F1_macro={m2["f1_macro"]:.4f}  F1_c0={m2["f1_0"]:.4f}')

# GAT val
with torch.no_grad():
    p_va_gat = torch.softmax(gat_model(
        torch.tensor(gat_sc_fit.transform(build_gat_x(tc_raw,dm_raw)).astype(np.float32),device=DEVICE),
        gat_edge),-1)[:,1].detach()
p_va_gat_np = p_va_gat[torch.tensor(va_idx,device=DEVICE)].cpu().numpy()
y_va_gat_np = gat_y[torch.tensor(va_idx,device=DEVICE)].cpu().numpy()
th_gat, _ = tune_threshold(p_va_gat_np, y_va_gat_np)
THRESHOLDS['GAT'] = th_gat
m_gat = compute_metrics(gat_y[torch.tensor(te_idx,device=DEVICE)].cpu().numpy(),
    (p_va_gat[torch.tensor(te_idx,device=DEVICE)].cpu().numpy()>=th_gat).astype(int))
print(f'  {"GAT":<12} th={th_gat:.3f}  F1_macro={m_gat["f1_macro"]:.4f}  F1_c0={m_gat["f1_0"]:.4f}')

# DualRNN val
def dual_probs(tc_a, dm_a, idx):
    tc_l=tc_a[idx,:L_dual]; dm_l=dm_a[idx,:L_dual]
    st_l=dual_scaler.transform(df.iloc[idx][dual_sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32))
    y_l = df[BIN_COL].values[idx].astype(int)
    ds=UAMDataset(tc_l.astype(np.float32),dm_l.astype(np.float32),st_l.astype(np.float32),y_l)
    ldr=DataLoader(ds,batch_size=512,shuffle=False); ps=[]
    with torch.no_grad():
        for tc_b,dm_b,st_b,_ in ldr:
            ps.append(torch.softmax(dual_model(tc_b.to(DEVICE),dm_b.to(DEVICE),st_b.to(DEVICE)),-1)[:,1].cpu().numpy())
    return np.concatenate(ps)

p_va_dual = dual_probs(tc_raw, dm_raw, va_idx)
y_va_dual = df[BIN_COL].values[va_idx].astype(int)
th_dual, _= tune_threshold(p_va_dual, y_va_dual)
THRESHOLDS['DualRNN'] = th_dual
p_te_dual = dual_probs(tc_raw, dm_raw, te_idx)
y_te_dual = df[BIN_COL].values[te_idx].astype(int)
m_dual2   = compute_metrics(y_te_dual, (p_te_dual>=th_dual).astype(int))
print(f'  {"DualRNN":<12} th={th_dual:.3f}  F1_macro={m_dual2["f1_macro"]:.4f}  F1_c0={m_dual2["f1_0"]:.4f}')

# ── Perturbation helpers ───────────────────────────────────────────────────────
tc_var = tc_raw[tr_idx].var()
dm_var = dm_raw[tr_idx].var()

def perturb(tc_a, dm_a, scenario, level):
    tc_p = tc_a.copy(); dm_p = dm_a.copy()
    rng  = np.random.default_rng(None)
    if scenario == 'missing_data':
        for arr in [tc_p, dm_p]:
            mask_p = rng.random(arr.shape) < level
            arr[mask_p] = 0.
    elif scenario == 'gaussian_noise':
        tc_p += rng.normal(0, level*np.sqrt(tc_var), tc_a.shape).astype(np.float32)
        dm_p += rng.normal(0, level*np.sqrt(dm_var), dm_a.shape).astype(np.float32)
    elif scenario == 'point_outliers':
        tc_sig = np.sqrt(tc_var); dm_sig = np.sqrt(dm_var)
        for arr, sig in [(tc_p, tc_sig), (dm_p, dm_sig)]:
            mask_p = rng.random(arr.shape) < level
            signs  = rng.choice([-1.,1.], size=mask_p.sum())
            arr[mask_p] = signs * OUTLIER_MAG * sig
    return tc_p, dm_p

def rebuild_panel(tc_a, dm_a, T_len):
    """Rebuild X_dyn panel tensor from perturbed raw arrays."""
    tc_s = tc_scaler.transform(tc_a.reshape(-1,1)).reshape(tc_a.shape).astype(np.float32)
    dm_s = dm_scaler.transform(dm_a.reshape(-1,1)).reshape(dm_a.shape).astype(np.float32)
    Xd_new = np.zeros((M,N,T_len,2), dtype=np.float32)
    for ri, row in df.iterrows():
        m2, n2 = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
        Xd_new[m2,n2,:,0] = tc_s[ri,:T_len]; Xd_new[m2,n2,:,1] = dm_s[ri,:T_len]
    return torch.tensor(Xd_new, device=DEVICE)

# ── Main robustness loop ───────────────────────────────────────────────────────
scenarios = {
    'missing_data':   MISSING_RATES,
    'gaussian_noise': NOISE_SIGMAS,
    'point_outliers': OUTLIER_RATES,
}

records = []
for scenario, levels in scenarios.items():
    print(f'\n--- {scenario} ---')
    for level in levels:
        for seed_i in range(N_SEEDS):
            set_seed(seed_i)
            tc_p, dm_p = perturb(tc_raw.copy(), dm_raw.copy(), scenario, level)

            # AGG-DGRU (Recency)
            Xd_p = rebuild_panel(tc_p, dm_p, T_agg)
            with torch.no_grad():
                prob_p = torch.softmax(agg_model(Xd_p, X_static, ni_t),-1)[...,1]
                p_te_p = prob_p[te_mask].cpu().numpy()
            y_te_agg = y_t[te_mask].cpu().numpy()
            m_agg_p = compute_metrics(y_te_agg, (p_te_p>=THRESHOLDS['AGG-DGRU']).astype(int))
            records.append({'model':'AGG-DGRU', 'scenario':scenario, 'level':level, 'seed':seed_i, **m_agg_p})

            # STGCN
            Xd_st = rebuild_panel(tc_p, dm_p, T_stgcn)
            with torch.no_grad():
                prob_st = torch.softmax(stgcn_model(Xd_st, X_static, A_norm_t),-1)[...,1]
                p_te_st = prob_st[te_mask].cpu().numpy()
            m_st_p = compute_metrics(y_te_agg, (p_te_st>=THRESHOLDS['STGCN']).astype(int))
            records.append({'model':'STGCN', 'scenario':scenario, 'level':level, 'seed':seed_i, **m_st_p})

            # GAT
            gat_x_p = gat_sc_fit.transform(build_gat_x(tc_p, dm_p)).astype(np.float32)
            with torch.no_grad():
                prob_gat_p = torch.softmax(gat_model(torch.tensor(gat_x_p,device=DEVICE),gat_edge),-1)[:,1].detach()
                p_te_gat_p = prob_gat_p[torch.tensor(te_idx,device=DEVICE)].cpu().numpy()
            y_te_gat2 = gat_y[torch.tensor(te_idx,device=DEVICE)].cpu().numpy()
            m_gat_p = compute_metrics(y_te_gat2, (p_te_gat_p>=THRESHOLDS['GAT']).astype(int))
            records.append({'model':'GAT', 'scenario':scenario, 'level':level, 'seed':seed_i, **m_gat_p})

            # DualRNN
            p_te_dual_p = dual_probs(tc_p, dm_p, te_idx)
            m_dual_p    = compute_metrics(y_te_dual, (p_te_dual_p>=THRESHOLDS['DualRNN']).astype(int))
            records.append({'model':'DualRNN', 'scenario':scenario, 'level':level, 'seed':seed_i, **m_dual_p})

        # Print summary for this level
        sub = [r for r in records if r['scenario']==scenario and r['level']==level]
        for mdl in ['AGG-DGRU','STGCN','GAT','DualRNN']:
            vals = [r['f1_macro'] for r in sub if r['model']==mdl]
            print(f'  {mdl:<12} level={level:.2f}  F1_macro={np.mean(vals):.4f}±{np.std(vals):.4f}')

# Save
rob_df = pd.DataFrame(records)
rob_csv = Path(ROB_DIR)/'robustness_all_models_recency.csv'
rob_df.to_csv(rob_csv, index=False)
print(f'\nRobustness results saved: {rob_csv}')

# ── Robustness plot ────────────────────────────────────────────────────────────
agg_df = rob_df.groupby(['model','scenario','level'])['f1_macro'].agg(['mean','std']).reset_index()
colors = {'AGG-DGRU':'#e74c3c','STGCN':'#2ecc71','GAT':'#f39c12','DualRNN':'#3498db'}
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Robustness Evaluation — AGG-DGRU (Recency-biased Attn) vs Baselines',
             fontsize=12, fontweight='bold')

for ax, (scenario, levels) in zip(axes, scenarios.items()):
    for mdl, clr in colors.items():
        sub = agg_df[(agg_df['model']==mdl)&(agg_df['scenario']==scenario)].sort_values('level')
        ax.plot(sub['level'], sub['mean'], color=clr, lw=2, marker='o', ms=5, label=mdl)
        ax.fill_between(sub['level'], sub['mean']-sub['std'], sub['mean']+sub['std'],
                        color=clr, alpha=0.12)
    ax.set_title(scenario.replace('_',' ').title()); ax.set_xlabel('Perturbation level')
    ax.set_ylabel('F1-macro'); ax.set_ylim(0,1.05)
    ax.legend(fontsize=8); ax.grid(alpha=0.3,ls='--')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.tight_layout()
fig.savefig(Path(ROB_DIR)/'robustness_all_models_recency.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Robustness plot saved: {Path(ROB_DIR)/'robustness_all_models_recency.png'}")
print('\nAll done.')
