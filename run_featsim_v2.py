# -*- coding: utf-8 -*-
"""
AGG-DGRU-FeatSim v2 — training improvements over v1:
  1. Linear warmup (20 ep) + CosineAnnealing decay
  2. Early stopping on val F1_c0  (not macro F1)
  3. focal_gamma 1.29 → 3.0       (harder focus on minority class)
  4. top_k 8 → 16                 (more similar training grids to attend to)
  5. MAX_EPOCHS 300 → 600, PATIENCE 50 → 80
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
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, balanced_accuracy_score, confusion_matrix,
)

CSV_PATH    = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR    = '/home/b5by/zhirong.b5by/work/willey revise/grid_split_results'
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED        = 42
MAX_EPOCHS  = 600
PATIENCE    = 80
WARMUP_EP   = 20      # linear warmup epochs
TOP_K_SIM   = 16     # feature-similarity top-K (v1 was 8)
T_EFF       = 32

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
             focal_gamma=3.0)          # v1 was 1.289

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')
print(f'Config: MAX_EPOCHS={MAX_EPOCHS}  PATIENCE={PATIENCE}  '
      f'WARMUP={WARMUP_EP}  TOP_K={TOP_K_SIM}  focal_gamma={AGG_P["focal_gamma"]}')

# ── utils ─────────────────────────────────────────────────────────────────────
def set_seed(s=SEED):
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

def tune_threshold_c0(prob_pos, y_true):
    """Tune threshold to maximise F1_c0 (class-0 F1)."""
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.02, 0.98, 241):
        pred = (prob_pos >= th).astype(int)
        sc   = f1_score(y_true, pred, pos_label=0, zero_division=0)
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

# ── panel builder (inductive only) ────────────────────────────────────────────
def build_panel(df, static_cols, static_scaler, tc_scaler, dm_scaler, T, train_grids):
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
        X_dyn_np[m,n,:,0] = tc_sc[row_i]
        X_dyn_np[m,n,:,1] = dm_sc[row_i]
        X_static_np[m,n]  = static_sc[row_i]
        y_np[m,n]          = int(row[BIN_COL])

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
    def __init__(self, static_dim, rnn_type, hidden_size, num_layers,
                 bidirectional, d_model, dropout):
        super().__init__()
        RNN = nn.LSTM if rnn_type=='lstm' else nn.GRU
        rod  = hidden_size*(2 if bidirectional else 1)
        kw   = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                    dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)
        self.pool_tc = TemporalAttnPool(rod)
        self.pool_dm = TemporalAttnPool(rod)
        self.static_enc = nn.Sequential(nn.LayerNorm(static_dim), nn.Linear(static_dim, rod),
                                         nn.GELU(), nn.Dropout(dropout))
        self.cross_gate = nn.Sequential(nn.Linear(rod*3, rod), nn.Sigmoid())
        self.fusion = nn.Sequential(nn.LayerNorm(rod*2), nn.Linear(rod*2, d_model),
                                    nn.GELU(), nn.Dropout(dropout))
    def forward(self, x_dyn, x_static):
        B,N,T,_ = x_dyn.shape
        tc = x_dyn[...,0:1].reshape(B*N,T,1)
        dm = x_dyn[...,1:2].reshape(B*N,T,1)
        st = x_static.reshape(B*N,-1)
        emb_tc,_ = self.pool_tc(self.rnn_tc(tc)[0])
        emb_dm,_ = self.pool_dm(self.rnn_dm(dm)[0])
        emb_st   = self.static_enc(st)
        g    = self.cross_gate(torch.cat([emb_tc, emb_dm, emb_st], -1))
        comb = g*emb_tc + (1-g)*emb_dm
        return self.fusion(torch.cat([comb, emb_st], -1)).reshape(B, N, -1)

class FeatSimBlock(nn.Module):
    def __init__(self, d, n_heads, top_k, dim_feedforward, dropout):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads; self.hd = d//n_heads
        self.scale   = self.hd**-0.5; self.top_k = top_k
        self.q  = nn.Linear(d, d, bias=False)
        self.k  = nn.Linear(d, d, bias=False)
        self.v  = nn.Linear(d, d, bias=False)
        self.o  = nn.Linear(d, d)
        self.gate = nn.Sequential(nn.Linear(d*2, d), nn.Sigmoid())
        self.drop = nn.Dropout(dropout)
        self.n1   = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.ffn  = nn.Sequential(nn.Linear(d, dim_feedforward), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(dim_feedforward, d))
    def forward(self, h, tr_idx):
        B, N, d = h.shape; H, HD = self.n_heads, self.hd
        h_tr = h[:, tr_idx, :]; N_tr = h_tr.shape[1]
        q = self.q(self.n1(h   )).view(B,N,   H,HD).transpose(1,2)
        k = self.k(self.n1(h_tr)).view(B,N_tr,H,HD).transpose(1,2)
        v = self.v(     h_tr    ).view(B,N_tr,H,HD).transpose(1,2)
        sim = torch.matmul(q, k.transpose(-1,-2)) * self.scale
        K   = min(self.top_k, N_tr)
        thr = sim.topk(K, dim=-1).values[...,-1:]
        sim = sim.masked_fill(sim < thr, -1e9)
        attn = self.drop(torch.softmax(sim, dim=-1))
        ctx  = torch.matmul(attn, v).transpose(1,2).reshape(B,N,d)
        ctx  = self.o(ctx)
        g    = self.gate(torch.cat([h, ctx], -1))
        h    = h + self.drop(g * ctx)
        return h + self.drop(self.ffn(self.n2(h)))

class AGGDGRU_FeatSim(nn.Module):
    def __init__(self, static_dim, p, top_k):
        super().__init__()
        self.enc = TemporalEncoder(static_dim, p['rnn_type'], p['hidden_size'],
                                   p['num_layers'], p['bidirectional'],
                                   p['d_model'], p['dropout'])
        self.spa = nn.ModuleList([
            FeatSimBlock(p['d_model'], p['nhead'], top_k,
                         p['dim_feedforward'], p['dropout'])
            for _ in range(p['num_spatial_layers'])])
        d = p['d_model']
        self.clf = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,d), nn.GELU(),
                                  nn.Dropout(p['dropout']), nn.Linear(d,2))
    def forward(self, x_dyn, x_static, tr_idx):
        h = self.enc(x_dyn, x_static)
        for blk in self.spa: h = blk(h, tr_idx)
        return self.clf(h)

# ── training ──────────────────────────────────────────────────────────────────
def run_featsim(model, Xd_t, Xs_t, Y_t, tr_idx, va_idx, te_idx):
    p    = AGG_P
    y_tr_np = Y_t[:,tr_idx].reshape(-1).cpu().numpy()
    crit = FocalLoss(weight=class_weights(y_tr_np[y_tr_np>=0]),
                     gamma=p['focal_gamma'])
    opt  = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])

    # warmup: lr/100 → lr over WARMUP_EP, then cosine down to lr*0.01
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=0.01, end_factor=1.0, total_iters=WARMUP_EP)
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=MAX_EPOCHS - WARMUP_EP, eta_min=p['lr']*0.01)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warmup_sched, cosine_sched], milestones=[WARMUP_EP])

    best_f1c0, best_state, best_th, no_improve = -1., None, 0.5, 0
    tr_idx_dev = tr_idx.to(DEVICE)

    for ep in range(1, MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits = model(Xd_t, Xs_t, tr_idx_dev)
        y_tr   = Y_t[:,tr_idx].reshape(-1)
        l_tr   = logits[:,tr_idx,:].reshape(-1,2)
        mask   = y_tr >= 0
        crit(l_tr[mask], y_tr[mask]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(Xd_t, Xs_t, tr_idx_dev), -1)[...,1]
            p_va = prob[:,va_idx].reshape(-1).cpu().numpy()
            y_va = Y_t[:,va_idx].reshape(-1).cpu().numpy()
            mva  = y_va >= 0
            # early stopping on val F1_c0
            val_th, val_f1c0 = tune_threshold_c0(p_va[mva], y_va[mva])

        if val_f1c0 > best_f1c0:
            best_f1c0, best_th, no_improve = val_f1c0, val_th, 0
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else:
            no_improve += 1

        lr_now = opt.param_groups[0]['lr']
        if ep <= WARMUP_EP or ep % 50 == 0 or ep == 1:
            print(f'  Ep {ep:03d} | lr={lr_now:.2e} | val_F1c0={val_f1c0:.4f} '
                  f'(th={val_th:.3f}) | ni={no_improve}/{PATIENCE}')
        if no_improve >= PATIENCE:
            print(f'  Early stop @{ep}. Best val_F1c0={best_f1c0:.4f}'); break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(Xd_t, Xs_t, tr_idx_dev), -1)[...,1]
        p_te = prob[:,te_idx].reshape(-1).cpu().numpy()
        y_te = Y_t[:,te_idx].reshape(-1).cpu().numpy()
        mte  = y_te >= 0
    pred = (p_te[mte] >= best_th).astype(int)
    m    = calc_metrics(y_te[mte], pred)
    print(f'\n  Test → F1_macro={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  '
          f'Prec_c0={m["prec_0"]:.4f}  Rec_c0={m["rec_0"]:.4f}  Bal={m["balanced_acc"]:.4f}')
    cm = confusion_matrix(y_te[mte], pred, labels=[0,1])
    print(f'  Confusion:\n  {cm}')
    print(f'  (c0: {cm[0,0]} correct / {cm[0].sum()} total, '
          f'false positives: {cm[1,0]})')
    return m

# ── main ──────────────────────────────────────────────────────────────────────
print('\n'+'='*70)
print(f'AGG-DGRU-FeatSim v2  (top_k={TOP_K_SIM}, focal_gamma={AGG_P["focal_gamma"]}, '
      f'warmup={WARMUP_EP}ep, stop_on=F1_c0)')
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
Xd,Xs,Y,gids = build_panel(df, static_cols, static_scaler, tc_sc, dm_sc, T_EFF, tr_grids)
Xd_t = torch.tensor(Xd, device=DEVICE)
Xs_t = torch.tensor(Xs, device=DEVICE)
Y_t  = torch.tensor(Y,  device=DEVICE)
tr_idx, va_idx, te_idx = panel_grid_masks(gids, tr_grids, va_grids, te_grids)

model = AGGDGRU_FeatSim(Xs_t.shape[-1], AGG_P, top_k=TOP_K_SIM).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Model params: {n_params:,}')

result = run_featsim(model, Xd_t, Xs_t, Y_t, tr_idx, va_idx, te_idx)

# ── summary ───────────────────────────────────────────────────────────────────
print('\n'+'='*90)
print('FINAL COMPARISON — Grid Split')
print('='*90)
print(f"{'Model':<28} {'F1_macro':>9} {'F1_c0':>7} {'Prec_c0':>9} {'Rec_c0':>8} {'Bal_Acc':>9}")
print('-'*90)
ref = [
    ('STGCN (v2)',               0.5452, 0.1287, 0.1529, 0.1111, 0.5398),
    ('DualRNN (v2)',              0.5403, 0.1215, 0.1341, 0.1111, 0.5372),
    ('GAT (v2)',                  0.5301, 0.1670, 0.1063, 0.3889, 0.6106),
    ('RF-Static',                 0.4874, 0.0000, 0.0000, 0.0000, 0.4986),
    ('AGG-DGRU-Trans',            0.4972, 0.0311, 0.0472, 0.0231, 0.4996),
    ('AGG-DGRU-Ind',              0.5145, 0.0678, 0.0870, 0.0556, 0.5128),
    ('AGG-DGRU-FeatSim v1(k=8)', 0.5639, 0.1705, 0.1697, 0.1713, 0.5642),
]
for name,fm,f0,p0,r0,ba in ref:
    print(f"  {name:<26} {fm:>9.4f} {f0:>7.4f} {p0:>9.4f} {r0:>8.4f} {ba:>9.4f}")
print('-'*90)
print(f"  {'AGG-DGRU-FeatSim v2(k=16)':<26} {result['f1_macro']:>9.4f} "
      f"{result['f1_0']:>7.4f} {result['prec_0']:>9.4f} "
      f"{result['rec_0']:>8.4f} {result['balanced_acc']:>9.4f}")
print('='*90)

out_csv = Path(SAVE_DIR) / 'grid_split_featsim_v2.csv'
pd.DataFrame([{'model':'AGG-DGRU-FeatSim-v2', **result}]).to_csv(out_csv, index=False)
print(f'Saved: {out_csv}')
