# -*- coding: utf-8 -*-
"""
DualRNN with data augmentation for robustness.

During training, each batch is randomly augmented with:
  - Random time-step masking   (rate ~ U[0, AUG_MISSING_MAX])
  - Gaussian noise             (σ ~ U[0, AUG_NOISE_MAX])
  - Point outlier injection    (rate ~ U[0, AUG_OUTLIER_MAX], magnitude ±5σ)

Applied independently to TC and DM with probability AUG_PROB.
Uses best Optuna hyperparameters. Results saved separately — nothing overwritten.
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
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix,
    precision_score, recall_score,
)

# ── CONFIG ──────────────────────────────────────────────────────────────────
CSV_PATH = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_dualrnn_augmented'

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED = 42
MAX_EPOCHS  = 200
PATIENCE    = 35

# Augmentation settings
AUG_PROB         = 0.8    # probability of applying ANY augmentation per sample
AUG_MISSING_MAX  = 0.30   # max missing rate per augmented sample
AUG_NOISE_MAX    = 1.5    # max Gaussian noise σ
AUG_OUTLIER_MAX  = 0.15   # max point outlier rate
AUG_OUTLIER_MAG  = 5.0    # ±nσ for outlier magnitude

# Best Optuna params
BEST_PARAMS = {
    'rnn_type': 'gru', 'hidden_size': 64, 'num_layers': 3,
    'bidirectional': True, 'dropout': 0.091, 'mlp_hidden': 192,
    'lr': 7.37e-4, 'weight_decay': 1.79e-5, 'batch_size': 256,
    'fixed_len': 32, 'focal_gamma': 2.406,
}

SPLIT_MODE = 'time'; TEST_SIZE = 0.2; VAL_SIZE = 0.2
LABEL_MAP  = {0: 0, 1: 1, 2: 1}
LAT_COL    = 'Latitude'; LON_COL_CANDIDATES = ['Longtitude','Longitude']
GRID_COL   = 'Grid ID'; MONTH_COL = 'month'; LABEL_COL = 'label'
SEQ_COL_TC = 'Traffic Congestion'; SEQ_COL_DM = 'Demand'
BIN_COL    = '_binary_label'

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')
print(f'Augmentation: prob={AUG_PROB}, missing≤{AUG_MISSING_MAX}, '
      f'noise_σ≤{AUG_NOISE_MAX}, outlier≤{AUG_OUTLIER_MAX}')

# ── SEED ────────────────────────────────────────────────────────────────────
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

# ── DATA HELPERS ─────────────────────────────────────────────────────────────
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

def load_df(path):
    df = pd.read_csv(path); df.columns = [str(c).strip() for c in df.columns]
    df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BIN_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BIN_COL] = df[BIN_COL].astype(int); return df

def try_eval(x):
    if isinstance(x, (list, np.ndarray)): return list(x)
    try: return ast.literal_eval(str(x))
    except: return []

def to_fixed(v, L):
    arr = [float(x) for x in try_eval(v)]
    return np.asarray(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)), dtype=np.float32)

def _split_once(idx, labels, ts, seed):
    idx = np.asarray(idx); ll = np.asarray(labels).astype(int)[idx]
    cnt = np.bincount(ll, minlength=2); st = ll if (len(np.unique(ll))==2 and np.all(cnt>=2)) else None
    try:    return train_test_split(idx,test_size=ts,random_state=seed,shuffle=True,stratify=st)
    except: return train_test_split(idx,test_size=ts,random_state=seed,shuffle=True)

def time_split(df):
    months = sorted(df[MONTH_COL].dropna().unique().tolist())
    n_te=max(1,int(np.ceil(len(months)*TEST_SIZE))); n_va=max(1,int(np.ceil(len(months)*VAL_SIZE)))
    if len(months)>=n_te+n_va+1:
        te_m=set(months[-n_te:]); va_m=set(months[-(n_te+n_va):-n_te]); tr_m=set(months[:-(n_te+n_va)])
        tr=df.index[df[MONTH_COL].isin(tr_m)].to_numpy(); va=df.index[df[MONTH_COL].isin(va_m)].to_numpy()
        te=df.index[df[MONTH_COL].isin(te_m)].to_numpy()
        if min(len(tr),len(va),len(te))>0:
            print(f'Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')
            return tr,va,te
    labels=df[BIN_COL].values.astype(int); all_idx=np.arange(len(df))
    tv,te=_split_once(all_idx,labels,TEST_SIZE,RANDOM_SEED)
    vr=min(max(VAL_SIZE/max(1e-12,1-TEST_SIZE),1e-6),1-1e-6)
    tr,va=_split_once(tv,labels,vr,RANDOM_SEED+1); return tr,va,te

# ── AUGMENTATION (applied per-sample in collate) ───────────────────────────
def augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """seq: [L] float array. Returns augmented copy."""
    seq = seq.copy()
    L = len(seq)

    # Missing: zero-out random time steps
    miss_rate = rng.uniform(0, AUG_MISSING_MAX)
    if miss_rate > 0:
        n_mask = max(1, int(L * miss_rate))
        idx = rng.choice(L, n_mask, replace=False)
        seq[idx] = 0.0

    # Gaussian noise
    sigma = rng.uniform(0, AUG_NOISE_MAX)
    if sigma > 0:
        seq += rng.normal(0, sigma, L).astype(np.float32)

    # Point outliers
    out_rate = rng.uniform(0, AUG_OUTLIER_MAX)
    if out_rate > 0:
        n_out = max(1, int(L * out_rate))
        idx   = rng.choice(L, n_out, replace=False)
        signs = rng.choice([-1., 1.], n_out)
        seq[idx] = (signs * AUG_OUTLIER_MAG).astype(np.float32)

    return seq

# ── DATASET ──────────────────────────────────────────────────────────────────
class UAMSeqDataset(Dataset):
    def __init__(self, df_split, sc, L, scaler, augment=False):
        self.tc  = np.stack([to_fixed(x,L) for x in df_split[SEQ_COL_TC]])
        self.dm  = np.stack([to_fixed(x,L) for x in df_split[SEQ_COL_DM]])
        raw = df_split[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
        self.st  = scaler.transform(raw).astype(np.float32)
        self.y   = df_split[BIN_COL].astype(int).values
        self.aug = augment

    def __len__(self): return len(self.y)

    def __getitem__(self, i):
        tc = self.tc[i].copy()
        dm = self.dm[i].copy()
        if self.aug and random.random() < AUG_PROB:
            rng = np.random.default_rng()  # fresh rng per sample
            tc  = augment_sequence(tc, rng)
            dm  = augment_sequence(dm, rng)
        return (torch.tensor(tc).unsqueeze(-1),
                torch.tensor(dm).unsqueeze(-1),
                torch.tensor(self.st[i]),
                torch.tensor(self.y[i]).long())

# ── MODEL ────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__(); self.register_buffer('weight', weight); self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        return ((1-torch.exp(-ce))**self.gamma * ce).mean()

class DualRNNClassifier(nn.Module):
    def __init__(self, rnn_type, hidden_size, num_layers, bidirectional,
                 dropout, static_dim, mlp_hidden):
        super().__init__()
        RNN=nn.LSTM if rnn_type=='lstm' else nn.GRU
        kw=dict(num_layers=num_layers,batch_first=True,bidirectional=bidirectional,
                dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1,hidden_size,**kw); self.rnn_dm=RNN(1,hidden_size,**kw)
        rod=hidden_size*(2 if bidirectional else 1)
        self.mlp=nn.Sequential(
            nn.Linear(rod*2+static_dim,mlp_hidden),nn.ReLU(),nn.Dropout(dropout),
            nn.Linear(mlp_hidden,mlp_hidden//2),nn.ReLU(),nn.Dropout(dropout),
            nn.Linear(mlp_hidden//2,2))
    def forward(self,tc,dm,st):
        return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:],
                                   self.rnn_dm(dm)[0][:,-1,:],st],1))

# ── METRICS ──────────────────────────────────────────────────────────────────
def compute_metrics(yt,yp):
    yt,yp=np.asarray(yt).astype(int),np.asarray(yp).astype(int)
    return {'acc':accuracy_score(yt,yp),'balanced_acc':balanced_accuracy_score(yt,yp),
            'f1_macro':f1_score(yt,yp,average='macro',zero_division=0),
            'f1_0':f1_score(yt,yp,pos_label=0,zero_division=0),
            'precision_0':precision_score(yt,yp,pos_label=0,zero_division=0),
            'recall_0':recall_score(yt,yp,pos_label=0,zero_division=0)}

@torch.no_grad()
def find_threshold(model, loader):
    model.eval(); probs,gts=[],[]
    for tc,dm,st,y in loader:
        tc,dm,st=tc.to(DEVICE),dm.to(DEVICE),st.to(DEVICE)
        probs.append(torch.softmax(model(tc,dm,st),1)[:,1].cpu().numpy()); gts.append(y.numpy())
    p=np.concatenate(probs); yt=np.concatenate(gts)
    best_th,best_sc=0.5,-1.
    for th in np.linspace(0.05,0.95,181):
        sc=f1_score(yt,(p>=th).astype(int),average='macro',zero_division=0)
        if sc>best_sc: best_sc,best_th=sc,float(th)
    return best_th,best_sc

@torch.no_grad()
def predict(model, loader, th):
    model.eval(); probs,gts=[],[]
    for tc,dm,st,y in loader:
        tc,dm,st=tc.to(DEVICE),dm.to(DEVICE),st.to(DEVICE)
        probs.append(torch.softmax(model(tc,dm,st),1)[:,1].cpu().numpy()); gts.append(y.numpy())
    p=np.concatenate(probs); yt=np.concatenate(gts)
    return yt,(p>=th).astype(int)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print('\nLoading data...')
df = load_df(CSV_PATH); sc = get_static_cols(df)
tr_idx,va_idx,te_idx = time_split(df)
df_tr=df.iloc[tr_idx].copy().reset_index(drop=True)
df_va=df.iloc[va_idx].copy().reset_index(drop=True)
df_te=df.iloc[te_idx].copy().reset_index(drop=True)
print(f'Train={len(df_tr)}, Val={len(df_va)}, Test={len(df_te)}')

p = BEST_PARAMS; L = p['fixed_len']
scaler = StandardScaler().fit(
    df_tr[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values)

# Augmented train, clean val/test
tr_loader = DataLoader(UAMSeqDataset(df_tr, sc, L, scaler, augment=True),
                       batch_size=p['batch_size'], shuffle=True)
va_loader = DataLoader(UAMSeqDataset(df_va, sc, L, scaler, augment=False),
                       batch_size=p['batch_size'], shuffle=False)
te_loader = DataLoader(UAMSeqDataset(df_te, sc, L, scaler, augment=False),
                       batch_size=p['batch_size'], shuffle=False)

static_dim = UAMSeqDataset(df_va, sc, L, scaler).st.shape[1]

# ── TRAIN ────────────────────────────────────────────────────────────────────
set_seed(RANDOM_SEED)
model = DualRNNClassifier(p['rnn_type'],p['hidden_size'],p['num_layers'],p['bidirectional'],
                           p['dropout'],static_dim,p['mlp_hidden']).to(DEVICE)

cls_w     = compute_class_weight('balanced',classes=np.array([0,1]),y=df_tr[BIN_COL].values)
criterion = FocalLoss(weight=torch.tensor(cls_w,dtype=torch.float32,device=DEVICE), gamma=p['focal_gamma'])
optimizer = torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=MAX_EPOCHS,eta_min=p['lr']*0.01)

best_score,best_epoch,best_state,best_threshold = -1.,-1,None,0.5
no_improve = 0; history = []

print(f'\nTraining with augmentation for {MAX_EPOCHS} epochs...')
for ep in range(1, MAX_EPOCHS+1):
    model.train(); total,n = 0.,0
    for tc,dm,st,y in tr_loader:
        tc,dm,st,y=tc.to(DEVICE),dm.to(DEVICE),st.to(DEVICE),y.to(DEVICE)
        optimizer.zero_grad(); loss=criterion(model(tc,dm,st),y)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step(); total+=loss.item()*len(y); n+=len(y)
    scheduler.step()

    th,score = find_threshold(model, va_loader)
    history.append({'epoch':ep,'train_loss':total/max(1,n),'lr':scheduler.get_last_lr()[0],
                    'val_f1_macro':score,'val_threshold':th})

    if score > best_score:
        best_score,best_epoch,best_threshold=score,ep,th
        best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        no_improve=0
    else:
        no_improve+=1

    if ep==1 or ep%10==0:
        print(f"Epoch {ep:03d} | loss={total/max(1,n):.4f} | lr={scheduler.get_last_lr()[0]:.2e} "
              f"| val_f1={score:.4f} (th={th:.3f}) | no_improve={no_improve}/{PATIENCE}")

    if no_improve>=PATIENCE:
        print(f"Early stop @ epoch {ep}. Best epoch {best_epoch}, val f1={best_score:.4f}")
        break

# Save
history_df = pd.DataFrame(history)
ckpt_path = str(Path(SAVE_DIR)/f'dualrnn_aug_val_f1_{best_score:.4f}.pt')
torch.save({'model_state_dict':best_state,'params':p,'static_cols':sc,
            'best_epoch':best_epoch,'best_val_score':best_score,'best_threshold':best_threshold,
            'aug_config':{'prob':AUG_PROB,'missing_max':AUG_MISSING_MAX,
                          'noise_max':AUG_NOISE_MAX,'outlier_max':AUG_OUTLIER_MAX}},ckpt_path)
history_df.to_csv(str(Path(SAVE_DIR)/'training_history.csv'),index=False)
print(f'\nCheckpoint: {ckpt_path}')

# ── CLEAN TEST EVALUATION ─────────────────────────────────────────────────────
model.load_state_dict(best_state)
y_te,p_te = predict(model, te_loader, best_threshold)
clean_m = compute_metrics(y_te,p_te)
print(f'\nBest epoch: {best_epoch}  threshold={best_threshold:.3f}')
print('Clean test metrics:', clean_m)
print('\nTest confusion matrix:'); print(confusion_matrix(y_te,p_te,labels=[0,1]))
print('\nTest classification report:')
print(classification_report(y_te,p_te,digits=4,zero_division=0))

# ── ROBUSTNESS RE-EVALUATION ──────────────────────────────────────────────────
print('\nRunning robustness tests on augmented model...')
N_SEEDS = 10
MISSING_RATES = [0.0,0.1,0.2,0.3,0.4,0.5]
NOISE_SIGMAS  = [0.0,0.5,1.0,1.5,2.0,3.0]
OUTLIER_RATES = [0.0,0.05,0.10,0.20,0.30]

def corrupt_missing(tc,dm,rate,seed):
    if rate==0.: return tc,dm
    rng=np.random.default_rng(seed); tc_o,dm_o=tc.clone(),dm.clone()
    N,L,_=tc.shape; n=max(1,int(L*rate))
    for i in range(N):
        tc_o[i,rng.choice(L,n,replace=False),0]=0.
        dm_o[i,rng.choice(L,n,replace=False),0]=0.
    return tc_o,dm_o

def corrupt_noise(tc,dm,sigma,seed):
    if sigma==0.: return tc,dm
    torch.manual_seed(seed); tc_o,dm_o=tc.clone(),dm.clone()
    tc_o=tc_o+sigma*torch.randn_like(tc_o); dm_o=dm_o+sigma*torch.randn_like(dm_o)
    return tc_o,dm_o

def corrupt_outlier(tc,dm,rate,seed):
    if rate==0.: return tc,dm
    rng=np.random.default_rng(seed); tc_o,dm_o=tc.clone(),dm.clone()
    N,L,_=tc.shape; n=max(1,int(L*rate))
    for i in range(N):
        idx=rng.choice(L,n,replace=False); sg=rng.choice([-1.,1.],n)
        tc_o[i,idx,0]=torch.tensor(sg*5.,dtype=torch.float32)
        idx=rng.choice(L,n,replace=False); sg=rng.choice([-1.,1.],n)
        dm_o[i,idx,0]=torch.tensor(sg*5.,dtype=torch.float32)
    return tc_o,dm_o

@torch.no_grad()
def eval_corrupted(model,loader,corrupt_fn,th):
    model.eval(); probs,gts=[],[]
    for tc,dm,st,y in loader:
        tc_c,dm_c=corrupt_fn(tc,dm); tc_c,dm_c,st=tc_c.to(DEVICE),dm_c.to(DEVICE),st.to(DEVICE)
        probs.append(torch.softmax(model(tc_c,dm_c,st),1)[:,1].cpu().numpy()); gts.append(y.numpy())
    p=np.concatenate(probs); yt=np.concatenate(gts)
    return yt,(p>=th).astype(int)

rows=[]
for scenario,level_col,levels,cfn_factory in [
    ('missing_data','missing_rate',MISSING_RATES,
     lambda r,s: (lambda tc,dm: corrupt_missing(tc,dm,r,s))),
    ('gaussian_noise','sigma',NOISE_SIGMAS,
     lambda r,s: (lambda tc,dm: corrupt_noise(tc,dm,r,s))),
    ('point_outliers','outlier_rate',OUTLIER_RATES,
     lambda r,s: (lambda tc,dm: corrupt_outlier(tc,dm,r,s))),
]:
    print(f'\n--- {scenario} ---')
    for level in levels:
        seed_res=[]
        for seed in range(N_SEEDS):
            yt,yp=eval_corrupted(model,te_loader,cfn_factory(level,seed+42),best_threshold)
            seed_res.append(compute_metrics(yt,yp))
        row={'scenario':scenario,level_col:level}
        for k in seed_res[0]:
            vals=[r[k] for r in seed_res]
            row[f'{k}_mean']=float(np.mean(vals)); row[f'{k}_std']=float(np.std(vals))
        rows.append(row)
        print(f"  {level_col}={level:.2f} | f1_macro={row['f1_macro_mean']:.4f}±{row['f1_macro_std']:.4f} "
              f"| f1_0={row['f1_0_mean']:.4f}±{row['f1_0_std']:.4f}")

rob_df=pd.DataFrame(rows)
rob_df.to_csv(str(Path(SAVE_DIR)/'robustness_augmented.csv'),index=False)

# ── ROBUSTNESS PLOT ────────────────────────────────────────────────────────────
scenarios_plot=[
    ('missing_data','missing_rate','Missing Rate',[0.0,0.1,0.2,0.3,0.4,0.5]),
    ('gaussian_noise','sigma','Noise Level (σ)',[0.0,0.5,1.0,1.5,2.0,3.0]),
    ('point_outliers','outlier_rate','Outlier Rate',[0.0,0.05,0.10,0.20,0.30]),
]
fig,axes=plt.subplots(1,3,figsize=(14,4.5))
fig.suptitle('DualRNN (Augmented) Robustness Under Data Corruption',fontsize=13,fontweight='bold')
C1,C2='#E41A1C','#377EB8'
for ax,(scenario,level_col,xlabel,levels) in zip(axes,scenarios_plot):
    sub=rob_df[rob_df['scenario']==scenario].sort_values(level_col)
    x=sub[level_col].values
    mu1=sub['f1_macro_mean'].values; sd1=sub['f1_macro_std'].values
    mu2=sub['f1_0_mean'].values;     sd2=sub['f1_0_std'].values
    ax.axhline(clean_m['f1_macro'],color=C1,ls=':',lw=1.2,alpha=0.6)
    ax.axhline(clean_m['f1_0'],    color=C2,ls=':',lw=1.2,alpha=0.6)
    ax.plot(x,mu1,'o-',color=C1,lw=2.,ms=5,label='Macro-F1')
    ax.fill_between(x,mu1-sd1,mu1+sd1,color=C1,alpha=0.15)
    ax.plot(x,mu2,'s--',color=C2,lw=2.,ms=5,label='F1 (Class 0)')
    ax.fill_between(x,mu2-sd2,mu2+sd2,color=C2,alpha=0.15)
    ax.set_title(scenario.replace('_',' ').title(),fontsize=11,fontweight='bold')
    ax.set_xlabel(xlabel,fontsize=10); ax.set_ylabel('Score',fontsize=10)
    ax.set_ylim(-0.02,1.05); ax.set_xticks(levels)
    ax.legend(fontsize=9,loc='lower left')
    ax.grid(True,alpha=0.3,ls='--'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
fig.savefig(str(Path(SAVE_DIR)/'robustness_augmented.png'),dpi=180,bbox_inches='tight')
plt.close(fig)
print(f'\nRobustness plot: {SAVE_DIR}/robustness_augmented.png')
print('Done.')
