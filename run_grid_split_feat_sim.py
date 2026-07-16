# -*- coding: utf-8 -*-
"""
AGG-DGRU-FeatSim: replace geographic LocalSpatAttn with feature-similarity
inductive attention. Each grid attends to top-K most similar TRAINING grid
embeddings (in learned projection space), not geographic neighbors.

Hypothesis: class-0 grids share distinctive TC/DM patterns; attending to
feature-similar training grids transfers that pattern signal to unseen test grids.

Compares (all under grid split, same seed=42):
  AGG-DGRU-Trans   : original geographic + transductive (all 1924 grids as neighbors)
  AGG-DGRU-Ind     : geographic + inductive  (training grids only as neighbors)
  AGG-DGRU-FeatSim : feature similarity + inductive (top-K similar training grids)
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

CSV_PATH   = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR   = '/home/b5by/zhirong.b5by/work/willey revise/grid_split_results'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED       = 42
MAX_EPOCHS = 300
PATIENCE   = 50
K_NBRS     = 8    # geographic neighbors (for Trans/Ind variants)
TOP_K_SIM  = 8    # feature-similarity top-K (for FeatSim variant)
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
             weight_decay=3.670129882717633e-05, focal_gamma=1.288650461458149)

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')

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

def tune_threshold(prob_pos, y_true):
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true, (prob_pos>=th).astype(int), average='macro', zero_division=0)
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
def build_panel(df, static_cols, static_scaler, tc_scaler, dm_scaler, T,
                train_grids, inductive=True):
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

    coords = grid_info[[LAT_COL,lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values

    if inductive:
        tr_pos     = np.array(sorted({gmap[g] for g in train_grids if g in gmap}))
        tr_coords  = coords[tr_pos]
        k_eff      = min(K_NBRS, len(tr_pos))
        _, neigh_l = NearestNeighbors(n_neighbors=k_eff).fit(tr_coords).kneighbors(coords)
        neigh_g    = tr_pos[neigh_l]
        max_deg    = k_eff + 1
        ni_np      = np.full((N, max_deg), -1, dtype=np.int64)
        for i in range(N):
            nb = [i] + neigh_g[i].tolist()
            ni_np[i, :len(nb)] = nb
    else:
        k_eff    = min(K_NBRS+1, N)
        _, neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
        A        = np.zeros((N,N), dtype=np.float32)
        for i,ns in enumerate(neigh):
            for j in ns[1:]: A[i,j]=A[j,i]=1.
        max_deg  = max((A[i]>0).sum()+1 for i in range(N))
        ni_np    = np.full((N,max_deg),-1,dtype=np.int64)
        for i in range(N):
            nb = [i]+[j for j in np.where(A[i]>0)[0].tolist()]
            ni_np[i,:len(nb)] = nb

    return X_dyn_np, X_static_np, y_np, grid_ids, ni_np

def panel_grid_masks(grid_ids, train_grids, val_grids, test_grids):
    gmap   = {g:i for i,g in enumerate(grid_ids)}
    tr_idx = torch.tensor([gmap[g] for g in train_grids if g in gmap], dtype=torch.long)
    va_idx = torch.tensor([gmap[g] for g in val_grids   if g in gmap], dtype=torch.long)
    te_idx = torch.tensor([gmap[g] for g in test_grids  if g in gmap], dtype=torch.long)
    return tr_idx, va_idx, te_idx

# ═══════════════════════════════════════════════════════════════════════════════
# SHARED TEMPORAL ENCODER (BiLSTM + cross-modal gate + fusion)
# ═══════════════════════════════════════════════════════════════════════════════
class TemporalAttnPool(nn.Module):
    def __init__(self,d):
        super().__init__(); self.s=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(self,x): w=torch.softmax(self.s(x).squeeze(-1),1); return (x*w.unsqueeze(-1)).sum(1),w

class TemporalEncoder(nn.Module):
    """Shared temporal + static encoder used by all AGG-DGRU variants."""
    def __init__(self, static_dim, rnn_type='lstm', hidden_size=64, num_layers=2,
                 bidirectional=True, d_model=128, dropout=0.1):
        super().__init__()
        RNN = nn.LSTM if rnn_type=='lstm' else nn.GRU
        rod  = hidden_size * (2 if bidirectional else 1)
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
        return self.fusion(torch.cat([comb, emb_st], -1)).reshape(B, N, -1)  # [B, N, d_model]

# ═══════════════════════════════════════════════════════════════════════════════
# SPATIAL ATTENTION VARIANTS
# ═══════════════════════════════════════════════════════════════════════════════
class LocalSpatAttn(nn.Module):
    """Original geographic attention (used by Trans and Ind variants)."""
    def __init__(self,d,h,drop=0.1):
        super().__init__()
        self.h=h; self.hd=d//h; self.sc=self.hd**-.5
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d); self.v=nn.Linear(d,d); self.o=nn.Linear(d,d)
        self.dr=nn.Dropout(drop)
    def forward(self,x,ni):
        B,N,D=x.shape; K=ni.shape[1]
        q=self.q(x).view(B,N,self.h,self.hd)
        k=self.k(x).view(B,N,self.h,self.hd)
        v=self.v(x).view(B,N,self.h,self.hd)
        valid=ni>=0; idx=ni.clamp(0)
        sc=(q.unsqueeze(2)*k[:,idx]).sum(-1)*self.sc
        sc=sc.masked_fill(~valid.view(1,N,K,1),-1e9)
        a=self.dr(torch.softmax(sc,2))
        return self.o((a.unsqueeze(-1)*v[:,idx]).sum(2).reshape(B,N,D))

class SpatBlock(nn.Module):
    def __init__(self,d,h,ff,drop):
        super().__init__()
        self.n1=nn.LayerNorm(d); self.attn=LocalSpatAttn(d,h,drop)
        self.gate=nn.Sequential(nn.Linear(d*2,d),nn.Sigmoid()); self.d1=nn.Dropout(drop)
        self.n2=nn.LayerNorm(d); self.ffn=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(drop),nn.Linear(ff,d)); self.d2=nn.Dropout(drop)
    def forward(self,x,ni):
        s=self.attn(self.n1(x),ni)
        x=x+self.d1(self.gate(torch.cat([x,s],-1))*s)
        return x+self.d2(self.ffn(self.n2(x)))

class FeatSimBlock(nn.Module):
    """
    Feature-similarity inductive spatial attention.

    Each grid (query) attends to the top-K most similar TRAINING grid embeddings
    (computed in learned projection space). No geographic prior — similarity is
    learned purely from TC/DM patterns + static features.

    At test time: test grid finds training grids with similar patterns and
    aggregates their representations, enabling inductive generalization.
    """
    def __init__(self, d, n_heads=2, top_k=8, dim_feedforward=192, dropout=0.1):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.hd      = d // n_heads
        self.scale   = self.hd ** -0.5
        self.top_k   = top_k
        # separate projections for query (all grids) and key/value (training grids)
        self.q  = nn.Linear(d, d, bias=False)
        self.k  = nn.Linear(d, d, bias=False)
        self.v  = nn.Linear(d, d, bias=False)
        self.o  = nn.Linear(d, d)
        # gated residual (same pattern as SpatBlock)
        self.gate = nn.Sequential(nn.Linear(d*2, d), nn.Sigmoid())
        self.drop = nn.Dropout(dropout)
        self.n1   = nn.LayerNorm(d)
        self.n2   = nn.LayerNorm(d)
        self.ffn  = nn.Sequential(nn.Linear(d, dim_feedforward), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(dim_feedforward, d))

    def forward(self, h, tr_idx):
        """
        h      : [B, N, d]   — all grid embeddings (train + val + test)
        tr_idx : [N_tr]      — indices of training grids in the panel
        """
        B, N, d = h.shape
        H, HD   = self.n_heads, self.hd
        h_tr    = h[:, tr_idx, :]       # [B, N_tr, d] — training grid embeddings only
        N_tr    = h_tr.shape[1]

        # project queries from all grids, keys/values from training grids only
        q = self.q(self.n1(h   )).view(B, N,    H, HD).transpose(1, 2)   # [B,H,N,HD]
        k = self.k(self.n1(h_tr)).view(B, N_tr, H, HD).transpose(1, 2)   # [B,H,N_tr,HD]
        v = self.v(     h_tr    ).view(B, N_tr, H, HD).transpose(1, 2)   # [B,H,N_tr,HD]

        sim = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [B, H, N, N_tr]

        # sparse top-K: mask out all but top-K similar training grids
        K = min(self.top_k, N_tr)
        topk_threshold = sim.topk(K, dim=-1).values[..., -1:]   # [B, H, N, 1]
        sim = sim.masked_fill(sim < topk_threshold, -1e9)

        attn = self.drop(torch.softmax(sim, dim=-1))             # [B, H, N, N_tr]
        ctx  = torch.matmul(attn, v)                              # [B, H, N, HD]
        ctx  = ctx.transpose(1, 2).reshape(B, N, d)              # [B, N, d]
        ctx  = self.o(ctx)

        # gated residual + FFN
        g = self.gate(torch.cat([h, ctx], -1))
        h = h + self.drop(g * ctx)
        return h + self.drop(self.ffn(self.n2(h)))

# ═══════════════════════════════════════════════════════════════════════════════
# FULL MODELS
# ═══════════════════════════════════════════════════════════════════════════════
class AGGDGRU_Geo(nn.Module):
    """Original architecture: geographic SpatBlock (Trans or Ind depending on ni)."""
    def __init__(self, static_dim, p):
        super().__init__()
        self.enc = TemporalEncoder(static_dim, p['rnn_type'], p['hidden_size'],
                                   p['num_layers'], p['bidirectional'], p['d_model'], p['dropout'])
        self.spa = nn.ModuleList([SpatBlock(p['d_model'], p['nhead'],
                                             p['dim_feedforward'], p['dropout'])
                                  for _ in range(p['num_spatial_layers'])])
        d = p['d_model']
        self.clf = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,d), nn.GELU(),
                                  nn.Dropout(p['dropout']), nn.Linear(d,2))
    def forward(self, x_dyn, x_static, ni, **_):
        h = self.enc(x_dyn, x_static)
        for blk in self.spa: h = blk(h, ni)
        return self.clf(h)

class AGGDGRU_FeatSim(nn.Module):
    """New architecture: feature-similarity FeatSimBlock (always inductive)."""
    def __init__(self, static_dim, p, top_k=TOP_K_SIM):
        super().__init__()
        self.enc = TemporalEncoder(static_dim, p['rnn_type'], p['hidden_size'],
                                   p['num_layers'], p['bidirectional'], p['d_model'], p['dropout'])
        self.spa = nn.ModuleList([FeatSimBlock(p['d_model'], p['nhead'],
                                               top_k, p['dim_feedforward'], p['dropout'])
                                  for _ in range(p['num_spatial_layers'])])
        d = p['d_model']
        self.clf = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,d), nn.GELU(),
                                  nn.Dropout(p['dropout']), nn.Linear(d,2))
    def forward(self, x_dyn, x_static, tr_idx, **_):
        h = self.enc(x_dyn, x_static)
        for blk in self.spa: h = blk(h, tr_idx)
        return self.clf(h)

# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════
def run_model(model, Xd_t, Xs_t, Y_t, tr_idx, va_idx, te_idx,
              spatial_arg, tag):
    """
    spatial_arg: ni tensor  for Geo models
                 tr_idx     for FeatSim model
    """
    p    = AGG_P
    crit = FocalLoss(weight=class_weights(
                         Y_t[:,tr_idx].reshape(-1).cpu().numpy()[
                             Y_t[:,tr_idx].reshape(-1).cpu().numpy()>=0]),
                     gamma=p['focal_gamma'])
    opt   = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=p['lr']*0.01)

    best_score, best_state, best_th, ni = -1., None, 0.5, 0

    for ep in range(1, MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits = model(Xd_t, Xs_t, spatial_arg)
        y_tr   = Y_t[:, tr_idx].reshape(-1)
        l_tr   = logits[:, tr_idx, :].reshape(-1, 2)
        mask   = y_tr >= 0
        crit(l_tr[mask], y_tr[mask]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(Xd_t, Xs_t, spatial_arg), -1)[..., 1]
            p_va = prob[:, va_idx].reshape(-1).cpu().numpy()
            y_va = Y_t[:, va_idx].reshape(-1).cpu().numpy()
            mva  = y_va >= 0
            val_th, score = tune_threshold(p_va[mva], y_va[mva])
        if score > best_score:
            best_score, best_th, ni = score, val_th, 0
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else:
            ni += 1
        if ep == 1 or ep % 50 == 0:
            print(f'  [{tag}] Ep {ep:03d} | val_f1={score:.4f} | ni={ni}/{PATIENCE}')
        if ni >= PATIENCE:
            print(f'  Early stop @{ep}. Best val_f1={best_score:.4f}'); break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(Xd_t, Xs_t, spatial_arg), -1)[..., 1]
        p_te = prob[:, te_idx].reshape(-1).cpu().numpy()
        y_te = Y_t[:, te_idx].reshape(-1).cpu().numpy()
        mte  = y_te >= 0
    pred = (p_te[mte] >= best_th).astype(int)
    m    = calc_metrics(y_te[mte], pred)
    print(f'\n  [{tag}] Test → F1_macro={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  '
          f'Prec_c0={m["prec_0"]:.4f}  Rec_c0={m["rec_0"]:.4f}  Bal={m["balanced_acc"]:.4f}')
    print(f'  Confusion:\n  {confusion_matrix(y_te[mte], pred, labels=[0,1])}')
    return m

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
print('\n'+'='*70)
print('AGG-DGRU: Trans vs Ind vs FeatSim  (Grid Split)')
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

results = {}

# ── 1. AGG-DGRU-Trans (original) ──────────────────────────────────────────────
print('\n'+'-'*60)
print('[1/3] AGG-DGRU-Trans (geographic, all grids as neighbors)')
set_seed()
Xd,Xs,Y,gids,ni_trans = build_panel(df,static_cols,static_scaler,tc_sc,dm_sc,T_EFF,
                                      tr_grids, inductive=False)
Xd_t=torch.tensor(Xd,device=DEVICE); Xs_t=torch.tensor(Xs,device=DEVICE)
Y_t =torch.tensor(Y, device=DEVICE)
tr_idx,va_idx,te_idx = panel_grid_masks(gids, tr_grids, va_grids, te_grids)
ni_t = torch.tensor(ni_trans, device=DEVICE)
results['AGG-DGRU-Trans'] = run_model(
    AGGDGRU_Geo(Xs_t.shape[-1], AGG_P).to(DEVICE),
    Xd_t, Xs_t, Y_t, tr_idx, va_idx, te_idx, ni_t, 'Trans')

# ── 2. AGG-DGRU-Ind (geographic, training grids only) ─────────────────────────
print('\n'+'-'*60)
print('[2/3] AGG-DGRU-Ind (geographic, training grids only as neighbors)')
set_seed()
Xd,Xs,Y,gids,ni_ind = build_panel(df,static_cols,static_scaler,tc_sc,dm_sc,T_EFF,
                                    tr_grids, inductive=True)
Xd_t=torch.tensor(Xd,device=DEVICE); Xs_t=torch.tensor(Xs,device=DEVICE)
Y_t =torch.tensor(Y, device=DEVICE)
tr_idx,va_idx,te_idx = panel_grid_masks(gids, tr_grids, va_grids, te_grids)
ni_t = torch.tensor(ni_ind, device=DEVICE)
results['AGG-DGRU-Ind'] = run_model(
    AGGDGRU_Geo(Xs_t.shape[-1], AGG_P).to(DEVICE),
    Xd_t, Xs_t, Y_t, tr_idx, va_idx, te_idx, ni_t, 'Ind')

# ── 3. AGG-DGRU-FeatSim (feature similarity) ──────────────────────────────────
print('\n'+'-'*60)
print(f'[3/3] AGG-DGRU-FeatSim (feature similarity, top-K={TOP_K_SIM} training grids)')
set_seed()
# FeatSim doesn't need ni; reuse same panel data (Xd_t, Xs_t, Y_t from above)
# tr_idx is passed directly to the model's forward as the "spatial arg"
results['AGG-DGRU-FeatSim'] = run_model(
    AGGDGRU_FeatSim(Xs_t.shape[-1], AGG_P, top_k=TOP_K_SIM).to(DEVICE),
    Xd_t, Xs_t, Y_t, tr_idx, va_idx, te_idx,
    tr_idx.to(DEVICE),   # spatial_arg = tr_idx for FeatSim
    'FeatSim')

# ── results ───────────────────────────────────────────────────────────────────
print('\n'+'='*90)
print(f'GRID-SPLIT RESULTS — AGG-DGRU Variants  (top_k={TOP_K_SIM})')
print('='*90)
print(f"{'Model':<22} {'F1_macro':>9} {'F1_c0':>7} {'Prec_c0':>9} {'Rec_c0':>8} {'Bal_Acc':>9}")
print('-'*90)

reference = [
    ('STGCN  (v2)',  0.5452, 0.1287, 0.1529, 0.1111, 0.5398),
    ('DualRNN (v2)', 0.5403, 0.1215, 0.1341, 0.1111, 0.5372),
    ('GAT    (v2)',  0.5301, 0.1670, 0.1063, 0.3889, 0.6106),
    ('RF-Static',    0.4874, 0.0000, 0.0000, 0.0000, 0.4986),
]
for name,fm,f0,p0,r0,ba in reference:
    print(f"  {name:<20} {fm:>9.4f} {f0:>7.4f} {p0:>9.4f} {r0:>8.4f} {ba:>9.4f}")
print('-'*90)
for name,m in results.items():
    print(f"  {name:<20} {m['f1_macro']:>9.4f} {m['f1_0']:>7.4f} "
          f"{m['prec_0']:>9.4f} {m['rec_0']:>8.4f} {m['balanced_acc']:>9.4f}")
print('='*90)

out_csv = Path(SAVE_DIR) / 'grid_split_feat_sim.csv'
pd.DataFrame([{'model':k,**v} for k,v in results.items()]).to_csv(out_csv, index=False)
print(f'Saved: {out_csv}')

# ── plot ──────────────────────────────────────────────────────────────────────
all_names = [r[0] for r in reference] + list(results.keys())
all_f1c0  = [r[2] for r in reference] + [results[k]['f1_0'] for k in results]
colors    = ['#aec6e8']*len(reference) + ['#e74c3c', '#e67e22', '#2ecc71']
fig, ax   = plt.subplots(figsize=(10,5))
bars = ax.bar(all_names, all_f1c0, color=colors, edgecolor='white', width=0.6)
for bar, v in zip(bars, all_f1c0):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.005, f'{v:.3f}',
            ha='center', fontsize=9, fontweight='bold')
ax.set_ylim(0, max(all_f1c0)*1.3 + 0.05)
ax.set_ylabel('F1 (class-0)', fontweight='bold')
ax.set_title(f'Grid-Split F1_c0 — AGG-DGRU Variants vs Baselines (top_k={TOP_K_SIM})',
             fontweight='bold')
ax.tick_params(axis='x', rotation=20)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(axis='y', alpha=0.3, ls='--')
plt.tight_layout()
fig.savefig(Path(SAVE_DIR)/'grid_split_feat_sim.png', dpi=150, bbox_inches='tight')
plt.close()
print('Plot saved.\nDone.')
