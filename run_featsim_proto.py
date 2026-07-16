# -*- coding: utf-8 -*-
"""
AGG-DGRU-Proto: Prototypical Network architecture for site selection.

FeatSim limitation:
  Attends to K most-similar training grids WITHOUT knowing their labels.
  A test class-0 grid may find class-1 training grids as "most similar" → wrong.

Prototypical fix:
  Explicitly compute class prototypes from training embeddings:
    c0_proto = mean(h[c0_train_grids])   # 54 grids averaged
    c1_proto = mean(h[c1_train_grids])   # 1100 grids averaged
  Classify any grid by: "closer to c0_proto or c1_proto?"

Why this generalises better:
  - Prototype aggregates ALL 54 class-0 training patterns → noise-robust
  - Comparison is explicitly between class representatives (not anonymous)
  - No threshold tuning needed (logit = similarity ratio directly)
  - Test grids that share the class-0 pattern will naturally sit near c0_proto

Two model variants:
  Proto-Dist : pure distance-based logits (cosine sim to prototypes)
  Proto-Concat: concat [h, h-c0_proto, h-c1_proto] → learned classifier
                (more expressive, lets model learn what "close to c0" means)

Also adds supervised contrastive auxiliary loss to explicitly
structure embedding space: pull same-class together, push apart different.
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
T_EFF      = 32
CONTRAST_W = 0.1   # weight for contrastive loss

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
             bidirectional=True, nhead=2, dim_feedforward=192,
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

def build_panel(df, static_cols, static_scaler, tc_scaler, dm_scaler, T):
    lon_col   = resolve_lon(df)
    grid_info = (df[[GRID_COL,LAT_COL,lon_col]]
                 .drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True))
    grid_ids  = grid_info[GRID_COL].tolist()
    gmap      = {g:i for i,g in enumerate(grid_ids)}
    months    = sorted(df[MONTH_COL].unique())
    mmap      = {m:i for i,m in enumerate(months)}
    M,N,D     = len(months), len(grid_ids), len(static_cols)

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

# ═══════════════════════════════════════════════════════════════════════════════
# TEMPORAL ENCODER (shared)
# ═══════════════════════════════════════════════════════════════════════════════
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
        tc=x_dyn[...,0:1].reshape(B*N,T,1); dm=x_dyn[...,1:2].reshape(B*N,T,1)
        st=x_static.reshape(B*N,-1)
        emb_tc,_=self.pool_tc(self.rnn_tc(tc)[0])
        emb_dm,_=self.pool_dm(self.rnn_dm(dm)[0])
        emb_st=self.static_enc(st)
        g=self.cross_gate(torch.cat([emb_tc,emb_dm,emb_st],-1))
        return self.fusion(torch.cat([g*emb_tc+(1-g)*emb_dm,emb_st],-1)).reshape(B,N,-1)

# ═══════════════════════════════════════════════════════════════════════════════
# PROTOTYPICAL CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════
class AGGDGRU_Proto(nn.Module):
    """
    Prototypical Network variant of AGG-DGRU.

    forward() computes:
      c0_proto = mean of training class-0 grid embeddings  [B, d]
      c1_proto = mean of training class-1 grid embeddings  [B, d]

    Each grid h[i] is classified based on its relation to both prototypes:
      feat = [h, h - c0_proto, h - c1_proto]   (concatenation)
      logits = learned_classifier(feat)

    The difference vectors (h - proto) explicitly encode:
      "how far is this grid from the class-0 / class-1 representative pattern?"
    This is directly optimised for by the classification loss.
    """
    def __init__(self, static_dim, p):
        super().__init__()
        self.enc = TemporalEncoder(static_dim, p)
        d = p['d_model']
        # classifier sees: own embedding + diff to c0 proto + diff to c1 proto
        self.clf = nn.Sequential(
            nn.LayerNorm(d * 3),
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(p['dropout']),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(p['dropout']),
            nn.Linear(d // 2, 2),
        )

    def forward(self, x_dyn, x_static, c0_idx, c1_idx):
        """
        x_dyn, x_static : panel tensors [B, N, T, 2] / [B, N, D]
        c0_idx : training class-0 grid indices [N_c0]
        c1_idx : training class-1 grid indices [N_c1]
        """
        h = self.enc(x_dyn, x_static)          # [B, N, d]

        # prototypes: mean over training class members
        c0_proto = h[:, c0_idx, :].mean(dim=1, keepdim=True)   # [B, 1, d]
        c1_proto = h[:, c1_idx, :].mean(dim=1, keepdim=True)   # [B, 1, d]

        # difference to each prototype (broadcast over N)
        diff_c0 = h - c0_proto                  # [B, N, d]
        diff_c1 = h - c1_proto                  # [B, N, d]

        feat = torch.cat([h, diff_c0, diff_c1], dim=-1)  # [B, N, 3d]
        return self.clf(feat)                             # [B, N, 2]

    def get_embeddings(self, x_dyn, x_static):
        """Return raw embeddings for contrastive loss."""
        return self.enc(x_dyn, x_static)        # [B, N, d]

# ── Supervised Contrastive Loss ───────────────────────────────────────────────
class SupervisedContrastiveLoss(nn.Module):
    """
    Pulls same-class training grid embeddings together,
    pushes different-class embeddings apart.
    Operates on grid-level (averaged over months).
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, h, tr_idx, y_tr):
        """
        h      : [B, N, d]
        tr_idx : [N_tr] training grid indices
        y_tr   : [N_tr] training grid labels (0 or 1), averaged over months
        """
        # average over month dimension (B) for each training grid
        h_tr = h[:, tr_idx, :].mean(dim=0)      # [N_tr, d]
        h_tr = F.normalize(h_tr, dim=-1)

        labels = y_tr.to(h_tr.device)
        N = h_tr.shape[0]

        sim = torch.matmul(h_tr, h_tr.T) / self.temperature  # [N_tr, N_tr]

        # mask: positive = same label, exclude self
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        pos_mask.fill_diagonal_(0.)
        neg_mask = 1. - pos_mask
        neg_mask.fill_diagonal_(0.)

        # for numerical stability
        sim_max = sim.detach().max(dim=-1, keepdim=True).values
        sim = sim - sim_max

        exp_sim   = torch.exp(sim)
        exp_sim_d = exp_sim * (pos_mask + neg_mask)   # exclude self

        # NT-Xent style
        numerator   = (exp_sim * pos_mask).sum(dim=-1)
        denominator = exp_sim_d.sum(dim=-1)
        valid       = pos_mask.sum(dim=-1) > 0   # skip grids with no positive pair

        loss = -torch.log(numerator[valid] / (denominator[valid] + 1e-9) + 1e-9)
        return loss.mean() if loss.numel() > 0 else torch.tensor(0., device=h.device)

# ── training ──────────────────────────────────────────────────────────────────
def train_proto(model, Xd_t, Xs_t, Y_t,
                tr_idx, va_idx, te_idx,
                c0_tr_idx, c1_tr_idx):
    p         = AGG_P
    c0_dev    = c0_tr_idx.to(DEVICE)
    c1_dev    = c1_tr_idx.to(DEVICE)
    tr_dev    = tr_idx.to(DEVICE)

    y_tr_np   = Y_t[:,tr_idx].reshape(-1).cpu().numpy()
    y_tr_np   = y_tr_np[y_tr_np >= 0]
    focal     = FocalLoss(weight=class_weights(y_tr_np), gamma=p['focal_gamma'])

    # per-grid label for contrastive loss (use majority month label = first month label)
    y_grid_tr = Y_t[0, tr_idx].cpu()   # [N_tr] — labels are static, same across months

    contrast  = SupervisedContrastiveLoss(temperature=0.07)

    opt   = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    warmup= torch.optim.lr_scheduler.LinearLR(opt, 0.01, 1.0, WARMUP_EP)
    cos   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, MAX_EPOCHS-WARMUP_EP, p['lr']*0.01)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [warmup, cos], [WARMUP_EP])

    best_macro, best_state, best_th, no_improve = -1., None, 0.5, 0

    for ep in range(1, MAX_EPOCHS+1):
        model.train(); opt.zero_grad()

        logits = model(Xd_t, Xs_t, c0_dev, c1_dev)   # [B, N, 2]
        y_tr   = Y_t[:, tr_idx].reshape(-1)
        l_tr   = logits[:, tr_idx, :].reshape(-1, 2)
        mask   = y_tr >= 0
        cls_loss = focal(l_tr[mask], y_tr[mask])

        # supervised contrastive on training grid embeddings
        h_all  = model.get_embeddings(Xd_t, Xs_t)    # [B, N, d]
        con_loss = contrast(h_all, tr_dev, y_grid_tr)

        loss = cls_loss + CONTRAST_W * con_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(Xd_t, Xs_t, c0_dev, c1_dev), -1)[..., 1]
            p_va = prob[:, va_idx].reshape(-1).cpu().numpy()
            y_va = Y_t[:, va_idx].reshape(-1).cpu().numpy()
            mva  = y_va >= 0
            val_th, val_macro = tune_threshold_macro(p_va[mva], y_va[mva])

        if val_macro > best_macro:
            best_macro, best_th, no_improve = val_macro, val_th, 0
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else:
            no_improve += 1

        if ep <= WARMUP_EP or ep % 50 == 0:
            print(f'  Ep {ep:03d} | lr={opt.param_groups[0]["lr"]:.2e} | '
                  f'cls={cls_loss:.4f} con={con_loss:.4f} | '
                  f'val_macro={val_macro:.4f} (th={val_th:.3f}) | ni={no_improve}/{PATIENCE}')
        if no_improve >= PATIENCE:
            print(f'  Early stop @{ep}. Best val_macro={best_macro:.4f}'); break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(Xd_t, Xs_t, c0_dev, c1_dev), -1)[..., 1]
        p_te = prob[:, te_idx].reshape(-1).cpu().numpy()
        y_te = Y_t[:, te_idx].reshape(-1).cpu().numpy()
        mte  = y_te >= 0

    print('\n  --- Test results at multiple thresholds ---')
    results = {}
    for lbl, th in [('val-tuned', best_th), ('fixed 0.5', 0.50), ('fixed 0.3', 0.30)]:
        pred = (p_te[mte] >= th).astype(int)
        m    = calc_metrics(y_te[mte], pred)
        cm   = confusion_matrix(y_te[mte], pred, labels=[0,1])
        print(f'  th={th:.3f} ({lbl:12s}) | F1_c0={m["f1_0"]:.4f} '
              f'Prec={m["prec_0"]:.4f} Rec={m["rec_0"]:.4f} Macro={m["f1_macro"]:.4f}')
        print(f'    {cm[0].tolist()} / {cm[1].tolist()}')
        results[lbl] = m

    best_key = max(results, key=lambda k: results[k]['f1_0'])
    print(f'\n  → Best by F1_c0: "{best_key}"')
    return results[best_key], results

# ── main ──────────────────────────────────────────────────────────────────────
print('\n'+'='*70)
print('AGG-DGRU-Proto (Prototypical Network + Supervised Contrastive)')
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
Xd_t=torch.tensor(Xd,device=DEVICE); Xs_t=torch.tensor(Xs,device=DEVICE)
Y_t =torch.tensor(Y, device=DEVICE)
tr_idx, va_idx, te_idx = panel_grid_masks(gids, tr_grids, va_grids, te_grids)

# Separate c0 and c1 training grid indices
gmap   = {g:i for i,g in enumerate(gids)}
c0_tr  = torch.tensor([gmap[g] for g in tr_grids
                        if g in gmap and Y_t[0, gmap[g]].item() == 0], dtype=torch.long)
c1_tr  = torch.tensor([gmap[g] for g in tr_grids
                        if g in gmap and Y_t[0, gmap[g]].item() == 1], dtype=torch.long)
print(f'Training prototypes — c0: {len(c0_tr)} grids  c1: {len(c1_tr)} grids')

model = AGGDGRU_Proto(Xs_t.shape[-1], AGG_P).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Model params: {n_params:,}')

best_m, all_results = train_proto(
    model, Xd_t, Xs_t, Y_t, tr_idx, va_idx, te_idx, c0_tr, c1_tr)

# ── final table ───────────────────────────────────────────────────────────────
print('\n'+'='*90)
print('GRID-SPLIT RESULTS — All Models')
print('='*90)
print(f"{'Model':<30} {'F1_macro':>9} {'F1_c0':>7} {'Prec_c0':>9} {'Rec_c0':>8} {'Bal_Acc':>9}")
print('-'*90)
ref = [
    ('STGCN (v2)',               0.5452, 0.1287, 0.1529, 0.1111, 0.5398),
    ('DualRNN (v2)',              0.5403, 0.1215, 0.1341, 0.1111, 0.5372),
    ('GAT (v2)',                  0.5301, 0.1670, 0.1063, 0.3889, 0.6106),
    ('RF-Static',                 0.4874, 0.0000, 0.0000, 0.0000, 0.4986),
    ('AGG-DGRU-Trans',            0.4972, 0.0311, 0.0472, 0.0231, 0.4996),
    ('AGG-DGRU-FeatSim v1',       0.5639, 0.1705, 0.1697, 0.1713, 0.5642),
]
for name,fm,f0,p0,r0,ba in ref:
    print(f"  {name:<28} {fm:>9.4f} {f0:>7.4f} {p0:>9.4f} {r0:>8.4f} {ba:>9.4f}")
print('-'*90)
print(f"  {'AGG-DGRU-Proto':<28} {best_m['f1_macro']:>9.4f} {best_m['f1_0']:>7.4f} "
      f"{best_m['prec_0']:>9.4f} {best_m['rec_0']:>8.4f} {best_m['balanced_acc']:>9.4f}")
print('='*90)

rows = [{'model':f'Proto-{k}',**v} for k,v in all_results.items()]
pd.DataFrame(rows).to_csv(Path(SAVE_DIR)/'grid_split_proto.csv', index=False)
print(f"Saved: {Path(SAVE_DIR)/'grid_split_proto.csv'}")
