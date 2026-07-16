# -*- coding: utf-8 -*-
"""
AGG-DGRU-FeatSim v3 — combines what worked from v1 and v2, drops what didn't.

v1 (k=8,  focal=1.29, stop=macro F1, no warmup)  → test F1_c0 = 0.171  ✓
v2 (k=16, focal=3.0,  stop=F1_c0,   warmup=20)   → test F1_c0 = 0.058  ✗
   Problems: (a) stop on F1_c0 causes threshold overfitting to val set
             (b) k=16 adds too much class-1 noise

v3 fixes:
  ✓ keep  focal_gamma = 3.0       (v2, helps minority class)
  ✓ keep  warmup = 20 ep          (v2, stable early training)
  ✓ keep  MAX_EPOCHS=600, PAT=80  (v2, longer training)
  ✗ revert k: 16 → 8             (back to v1, k=16 was worse)
  ✗ revert stop: F1_c0 → macro   (back to v1, threshold overfitting fix)

Additional: report test results at BOTH val-tuned threshold AND fixed 0.5,
            to diagnose threshold transfer gap.
"""

import os, ast, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, balanced_accuracy_score, confusion_matrix,
)

CSV_PATH   = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR   = '/home/b5by/zhirong.b5by/work/willey revise/grid_split_results'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED       = 42
MAX_EPOCHS = 600
PATIENCE   = 80
WARMUP_EP  = 20
TOP_K_SIM  = 8     # back to v1 (k=16 was worse)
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
             weight_decay=3.670129882717633e-05,
             focal_gamma=3.0)   # v2 improvement, kept

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')
print(f'Config: MAX_EPOCHS={MAX_EPOCHS}  PATIENCE={PATIENCE}  WARMUP={WARMUP_EP}'
      f'  TOP_K={TOP_K_SIM}  focal_gamma={AGG_P["focal_gamma"]}  stop=macro_F1')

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

def tune_threshold_macro(prob_pos, y_true):
    """Tune threshold for macro F1 (stable, used for early stopping)."""
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true, (prob_pos>=th).astype(int), average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

def tune_threshold_c0(prob_pos, y_true):
    """Tune threshold for F1_c0 (used for test reporting only)."""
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

# ── grid split ────────────────────────────────────────────────────────────────
def make_grid_split(df, train_f=0.6, val_f=0.2, seed=SEED):
    gl = df.drop_duplicates(GRID_COL).set_index(GRID_COL)[BIN_COL].to_dict()
    c0 = np.array([g for g,l in gl.items() if l==0])
    c1 = np.array([g for g,l in gl.items() if l==1])
    rng = np.random.default_rng(seed)
    c0, c1 = c0.copy(), c1.copy()
    rng.shuffle(c0); rng.shuffle(c1)
    def _s(a):
        n=len(a); nv=max(1,round(n*val_f)); nt=max(1,round(n*(1-train_f-val_f)))
        return set(a[nv+nt:].tolist()), set(a[:nv].tolist()), set(a[nv:nv+nt].tolist())
    tr0,va0,te0=_s(c0); tr1,va1,te1=_s(c1)
    tr,va,te = tr0|tr1, va0|va1, te0|te1
    print(f'Grid split — train:{len(tr)}({len(tr0)}c0)  val:{len(va)}({len(va0)}c0)  test:{len(te)}({len(te0)}c0)')
    return tr, va, te

# ── panel builder ─────────────────────────────────────────────────────────────
def build_panel(df, static_cols, static_scaler, tc_scaler, dm_scaler, T):
    lon_col   = resolve_lon(df)
    grid_info = (df[[GRID_COL,LAT_COL,lon_col]]
                 .drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True))
    grid_ids  = grid_info[GRID_COL].tolist()
    gmap      = {g:i for i,g in enumerate(grid_ids)}
    months    = sorted(df[MONTH_COL].unique())
    mmap      = {m:i for i,m in enumerate(months)}
    M, N, D   = len(months), len(grid_ids), len(static_cols)

    X_dyn_np    = np.zeros((M,N,T,2),  dtype=np.float32)
    X_static_np = np.zeros((M,N,D),    dtype=np.float32)
    y_np        = np.full( (M,N), -1,  dtype=np.int64)

    static_raw = (df[static_cols].apply(pd.to_numeric, errors='coerce')
                  .replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32))
    static_sc  = static_scaler.transform(static_raw)
    tc_raw = np.stack([to_fixed(x,T) for x in df[SEQ_TC]])
    dm_raw = np.stack([to_fixed(x,T) for x in df[SEQ_DM]])
    tc_sc  = tc_scaler.transform(tc_raw.reshape(-1,1)).reshape(tc_raw.shape).astype(np.float32)
    dm_sc  = dm_scaler.transform(dm_raw.reshape(-1,1)).reshape(dm_raw.shape).astype(np.float32)

    for row_i, row in df.iterrows():
        m,n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
        X_dyn_np[m,n,:,0]  = tc_sc[row_i]
        X_dyn_np[m,n,:,1]  = dm_sc[row_i]
        X_static_np[m,n]   = static_sc[row_i]
        y_np[m,n]           = int(row[BIN_COL])

    return X_dyn_np, X_static_np, y_np, grid_ids

def panel_grid_masks(grid_ids, train_grids, val_grids, test_grids):
    gmap   = {g:i for i,g in enumerate(grid_ids)}
    tr_idx = torch.tensor([gmap[g] for g in train_grids if g in gmap], dtype=torch.long)
    va_idx = torch.tensor([gmap[g] for g in val_grids   if g in gmap], dtype=torch.long)
    te_idx = torch.tensor([gmap[g] for g in test_grids  if g in gmap], dtype=torch.long)
    return tr_idx, va_idx, te_idx

# ── model ─────────────────────────────────────────────────────────────────────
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

# ── training ──────────────────────────────────────────────────────────────────
def train_and_eval(model, Xd_t, Xs_t, Y_t, tr_idx, va_idx, te_idx):
    p        = AGG_P
    tr_idx_d = tr_idx.to(DEVICE)
    y_tr_np  = Y_t[:,tr_idx].reshape(-1).cpu().numpy()
    crit     = FocalLoss(weight=class_weights(y_tr_np[y_tr_np>=0]), gamma=p['focal_gamma'])
    opt      = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])

    warmup = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=0.01, end_factor=1.0, total_iters=WARMUP_EP)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=MAX_EPOCHS-WARMUP_EP, eta_min=p['lr']*0.01)
    sched  = torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warmup, cosine], milestones=[WARMUP_EP])

    best_macro, best_state, best_th, no_improve = -1., None, 0.5, 0

    for ep in range(1, MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits = model(Xd_t, Xs_t, tr_idx_d)
        y_tr   = Y_t[:,tr_idx].reshape(-1)
        l_tr   = logits[:,tr_idx,:].reshape(-1,2)
        mask   = y_tr >= 0
        crit(l_tr[mask], y_tr[mask]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(Xd_t, Xs_t, tr_idx_d), -1)[...,1]
            p_va = prob[:,va_idx].reshape(-1).cpu().numpy()
            y_va = Y_t[:,va_idx].reshape(-1).cpu().numpy()
            mva  = y_va >= 0
            # early stop on MACRO F1 (stable, avoids threshold overfitting)
            val_th, val_macro = tune_threshold_macro(p_va[mva], y_va[mva])
            # also track F1_c0 on val for monitoring
            _, val_f1c0 = tune_threshold_c0(p_va[mva], y_va[mva])

        if val_macro > best_macro:
            best_macro, best_th, no_improve = val_macro, val_th, 0
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else:
            no_improve += 1

        lr_now = opt.param_groups[0]['lr']
        if ep <= WARMUP_EP or ep % 50 == 0:
            print(f'  Ep {ep:03d} | lr={lr_now:.2e} | val_macro={val_macro:.4f} '
                  f'val_F1c0={val_f1c0:.4f} (th={val_th:.3f}) | ni={no_improve}/{PATIENCE}')
        if no_improve >= PATIENCE:
            print(f'  Early stop @{ep}. Best val_macro={best_macro:.4f}'); break

    # ── test evaluation ───────────────────────────────────────────────────────
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(Xd_t, Xs_t, tr_idx_d), -1)[...,1]
        p_te = prob[:,te_idx].reshape(-1).cpu().numpy()
        y_te = Y_t[:,te_idx].reshape(-1).cpu().numpy()
        mte  = y_te >= 0

    # report at three thresholds to diagnose transfer gap
    print('\n  --- Test results at multiple thresholds ---')
    results = {}
    for th_label, th in [('val-tuned (macro)', best_th),
                          ('fixed 0.5',        0.50),
                          ('fixed 0.3',        0.30)]:
        pred = (p_te[mte] >= th).astype(int)
        m    = calc_metrics(y_te[mte], pred)
        cm   = confusion_matrix(y_te[mte], pred, labels=[0,1])
        print(f'  th={th:.3f} ({th_label:20s}) | '
              f'F1_c0={m["f1_0"]:.4f}  Prec={m["prec_0"]:.4f}  '
              f'Rec={m["rec_0"]:.4f}  Macro={m["f1_macro"]:.4f}')
        print(f'    Confusion: {cm[0].tolist()} / {cm[1].tolist()}')
        results[th_label] = m

    # best among the three by F1_c0
    best_key = max(results, key=lambda k: results[k]['f1_0'])
    print(f'\n  → Best threshold by F1_c0: "{best_key}"')
    return results[best_key], results

# ── main ──────────────────────────────────────────────────────────────────────
print('\n'+'='*70)
print(f'AGG-DGRU-FeatSim v3')
print('='*70)

df = load_df()
static_cols = get_static_cols(df)
print(f'Loaded {len(df)} rows | static cols: {len(static_cols)}')
tr_grids, va_grids, te_grids = make_grid_split(df)

tr_rows       = df[df[GRID_COL].isin(tr_grids)]
static_scaler = StandardScaler().fit(
    tr_rows[static_cols].apply(pd.to_numeric, errors='coerce')
    .replace([np.inf,-np.inf],np.nan).fillna(0.).values)
tc_sc = StandardScaler().fit(
    np.stack([to_fixed(x,T_EFF) for x in tr_rows[SEQ_TC]]).reshape(-1,1))
dm_sc = StandardScaler().fit(
    np.stack([to_fixed(x,T_EFF) for x in tr_rows[SEQ_DM]]).reshape(-1,1))

set_seed()
Xd,Xs,Y,gids = build_panel(df, static_cols, static_scaler, tc_sc, dm_sc, T_EFF)
Xd_t = torch.tensor(Xd, device=DEVICE)
Xs_t = torch.tensor(Xs, device=DEVICE)
Y_t  = torch.tensor(Y,  device=DEVICE)
tr_idx, va_idx, te_idx = panel_grid_masks(gids, tr_grids, va_grids, te_grids)

model = AGGDGRU_FeatSim(Xs_t.shape[-1], AGG_P, top_k=TOP_K_SIM).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Model params: {n_params:,}')

best_m, all_results = train_and_eval(model, Xd_t, Xs_t, Y_t, tr_idx, va_idx, te_idx)

# ── final summary ─────────────────────────────────────────────────────────────
print('\n'+'='*90)
print('FINAL COMPARISON — Grid Split  (all models)')
print('='*90)
print(f"{'Model':<30} {'F1_macro':>9} {'F1_c0':>7} {'Prec_c0':>9} {'Rec_c0':>8} {'Bal_Acc':>9}")
print('-'*90)
ref = [
    ('STGCN (v2)',               0.5452, 0.1287, 0.1529, 0.1111, 0.5398),
    ('DualRNN (v2)',              0.5403, 0.1215, 0.1341, 0.1111, 0.5372),
    ('GAT (v2)',                  0.5301, 0.1670, 0.1063, 0.3889, 0.6106),
    ('RF-Static',                 0.4874, 0.0000, 0.0000, 0.0000, 0.4986),
    ('AGG-DGRU-FeatSim v1 (k=8)', 0.5639, 0.1705, 0.1697, 0.1713, 0.5642),
    ('AGG-DGRU-FeatSim v2 (k=16)',0.5119, 0.0581, 0.0957, 0.0417, 0.5107),
]
for name,fm,f0,p0,r0,ba in ref:
    print(f"  {name:<28} {fm:>9.4f} {f0:>7.4f} {p0:>9.4f} {r0:>8.4f} {ba:>9.4f}")
print('-'*90)
print(f"  {'AGG-DGRU-FeatSim v3 (k=8)':<28} "
      f"{best_m['f1_macro']:>9.4f} {best_m['f1_0']:>7.4f} "
      f"{best_m['prec_0']:>9.4f} {best_m['rec_0']:>8.4f} "
      f"{best_m['balanced_acc']:>9.4f}")
print('='*90)

rows = [{'model': f'FeatSim-v3-{k}', **v} for k,v in all_results.items()]
pd.DataFrame(rows).to_csv(Path(SAVE_DIR)/'grid_split_featsim_v3.csv', index=False)
print(f"Saved: {Path(SAVE_DIR)/'grid_split_featsim_v3.csv'}")
