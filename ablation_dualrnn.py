# -*- coding: utf-8 -*-
"""
Ablation study for DualRNN — inference-time input zeroing.
No retraining needed. Reveals which components drive the near-perfect F1.

Variants:
  full         — original model (baseline)
  no_tc        — zero out TC input  (rnn_tc receives all zeros)
  no_dm        — zero out DM input  (rnn_dm receives all zeros)
  no_static    — zero out static features
  no_tc_no_st  — DM branch only (most minimal)
  dm_mean_only — replace DM sequence with its mean repeated (no temporal info)
"""

import ast, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix,
)

# ── CONFIG ───────────────────────────────────────────────────────────────────
CKPT     = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn/dual_rnn_server_val_f1_macro_1.0000.pt'
CSV      = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness'
DEVICE   = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')

# ── DATA ─────────────────────────────────────────────────────────────────────
def to_fixed(v, L):
    try: arr = [float(x) for x in ast.literal_eval(str(v))]
    except: arr = []
    return np.array(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)), dtype=np.float32)

df = pd.read_csv(CSV); df.columns = [str(c).strip() for c in df.columns]
df['_bin'] = df['label'].map({0:0,1:1,2:1})
df = df.dropna(subset=['_bin','Traffic Congestion','Demand']).copy().reset_index(drop=True)
df['_bin'] = df['_bin'].astype(int)

ckpt   = torch.load(CKPT, map_location=DEVICE, weights_only=False)
p      = ckpt['params']; L = p['fixed_len']; sc_cols = ckpt['static_cols']

months = sorted(df['month'].unique())
tr_idx = df.index[df['month'].isin(set(months[:6]))].to_numpy()
te_idx = df.index[df['month'].isin(set(months[9:]))].to_numpy()

scaler = StandardScaler().fit(
    df.iloc[tr_idx][sc_cols].apply(pd.to_numeric, errors='coerce')
    .replace([np.inf,-np.inf], np.nan).fillna(0.).values)

tc_all = np.stack([to_fixed(x, L) for x in df['Traffic Congestion']])
dm_all = np.stack([to_fixed(x, L) for x in df['Demand']])
st_all = scaler.transform(
    df[sc_cols].apply(pd.to_numeric, errors='coerce')
    .replace([np.inf,-np.inf], np.nan).fillna(0.).values.astype(np.float32))
y_all  = df['_bin'].values.astype(int)

tc_te = tc_all[te_idx]; dm_te = dm_all[te_idx]
st_te = st_all[te_idx]; y_te  = y_all[te_idx]

# ── MODEL ────────────────────────────────────────────────────────────────────
class DualRNN(nn.Module):
    def __init__(self, p, static_dim):
        super().__init__()
        R = nn.LSTM if p['rnn_type']=='lstm' else nn.GRU
        kw = dict(num_layers=p['num_layers'], batch_first=True,
                  bidirectional=p['bidirectional'],
                  dropout=p['dropout'] if p['num_layers']>1 else 0.)
        self.rnn_tc = R(1, p['hidden_size'], **kw)
        self.rnn_dm = R(1, p['hidden_size'], **kw)
        rod = p['hidden_size'] * (2 if p['bidirectional'] else 1)
        self.mlp = nn.Sequential(
            nn.Linear(rod*2 + static_dim, p['mlp_hidden']),
            nn.ReLU(), nn.Dropout(p['dropout']),
            nn.Linear(p['mlp_hidden'], 2))
    def forward(self, tc, dm, st):
        e_tc = self.rnn_tc(tc)[0][:, -1, :]
        e_dm = self.rnn_dm(dm)[0][:, -1, :]
        return self.mlp(torch.cat([e_tc, e_dm, st], 1))

model = DualRNN(p, st_te.shape[1]).to(DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

# ── INFERENCE ────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(tc_np, dm_np, st_np, threshold=0.5):
    tc_t = torch.tensor(tc_np).unsqueeze(-1).to(DEVICE)
    dm_t = torch.tensor(dm_np).unsqueeze(-1).to(DEVICE)
    st_t = torch.tensor(st_np.astype(np.float32)).to(DEVICE)
    # batch to avoid OOM
    probs = []
    for i in range(0, len(tc_t), 512):
        logits = model(tc_t[i:i+512], dm_t[i:i+512], st_t[i:i+512])
        probs.append(torch.softmax(logits, 1)[:,1].cpu().numpy())
    probs = np.concatenate(probs)
    return (probs >= threshold).astype(int), probs

def metrics(y_true, y_pred):
    return {
        'F1_macro':     round(f1_score(y_true, y_pred, average='macro', zero_division=0), 4),
        'F1_class0':    round(f1_score(y_true, y_pred, pos_label=0,     zero_division=0), 4),
        'F1_class1':    round(f1_score(y_true, y_pred, pos_label=1,     zero_division=0), 4),
        'Prec_class0':  round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        'Rec_class0':   round(recall_score(y_true, y_pred, pos_label=0,    zero_division=0), 4),
        'Balanced_Acc': round(balanced_accuracy_score(y_true, y_pred), 4),
        'Accuracy':     round(accuracy_score(y_true, y_pred), 4),
    }

# ── ABLATION VARIANTS ────────────────────────────────────────────────────────
ZERO_TC = np.zeros_like(tc_te)
ZERO_DM = np.zeros_like(dm_te)
ZERO_ST = np.zeros_like(st_te)

# dm_mean_only: replace each DM sequence with its mean repeated across all timesteps
dm_mean_rep = dm_te.mean(axis=1, keepdims=True) * np.ones((1, L), dtype=np.float32)

variants = [
    ('Full model (baseline)',        tc_te,   dm_te,       st_te),
    ('No TC  (zero TC input)',        ZERO_TC, dm_te,       st_te),
    ('No DM  (zero DM input)',        tc_te,   ZERO_DM,     st_te),
    ('No Static (zero static)',       tc_te,   dm_te,       ZERO_ST),
    ('DM branch only (no TC, no St)', ZERO_TC, dm_te,       ZERO_ST),
    ('DM mean only  (no temporal)',   ZERO_TC, dm_mean_rep, ZERO_ST),
    ('TC branch only (no DM, no St)', tc_te,   ZERO_DM,     ZERO_ST),
]

print('\n' + '='*90)
print(f"{'Variant':<40} {'F1_macro':>9} {'F1_c0':>7} {'Prec_c0':>9} {'Rec_c0':>8} {'Bal_Acc':>9}")
print('='*90)

rows = []
for name, tc_in, dm_in, st_in in variants:
    pred, _ = predict(tc_in, dm_in, st_in)
    m = metrics(y_te, pred)
    rows.append({'Variant': name, **m})
    drop = '' if name.startswith('Full') else f"  (Δ F1_macro={m['F1_macro']-rows[0]['F1_macro']:+.4f})"
    print(f"{name:<40} {m['F1_macro']:>9.4f} {m['F1_class0']:>7.4f} {m['Prec_class0']:>9.4f} {m['Rec_class0']:>8.4f} {m['Balanced_Acc']:>9.4f}{drop}")

print('='*90)

# Confusion matrix for key variants
print('\n--- Confusion Matrices ---')
for name, tc_in, dm_in, st_in in variants[:5]:
    pred, _ = predict(tc_in, dm_in, st_in)
    cm = confusion_matrix(y_te, pred, labels=[0,1])
    print(f'\n[{name}]')
    print(f'  [[{cm[0,0]:4d} {cm[0,1]:4d}]   (class_0: {cm[0,0]} correct, {cm[0,1]} missed)')
    print(f'   [{cm[1,0]:4d} {cm[1,1]:4d}]]  (class_1: {cm[1,1]} correct, {cm[1,0]} false alarm)')

# ── SAVE ─────────────────────────────────────────────────────────────────────
df_out = pd.DataFrame(rows)
out_csv = f'{SAVE_DIR}/ablation_dualrnn.csv'
df_out.to_csv(out_csv, index=False)
print(f'\nSaved: {out_csv}')

# ── PLOT ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('DualRNN Ablation — Input Component Contribution', fontsize=13, fontweight='bold')

metrics_plot = [('F1_macro','F1 Macro'), ('F1_class0','F1 Class-0'), ('Prec_class0','Precision Class-0')]
colors = ['#2ecc71' if i==0 else '#e74c3c' for i in range(len(rows))]

for ax, (mcol, mlabel) in zip(axes, metrics_plot):
    vals  = [r[mcol] for r in rows]
    names = [r['Variant'].split('(')[0].strip() for r in rows]
    bars  = ax.barh(names, vals, color=colors, edgecolor='white', height=0.6)
    ax.axvline(rows[0][mcol], color='gray', ls='--', lw=1.2, label='Full model')
    ax.set_xlim(0, 1.08)
    ax.set_title(mlabel, fontsize=11, fontweight='bold')
    ax.set_xlabel('Score')
    for bar, v in zip(bars, vals):
        ax.text(v + 0.01, bar.get_y() + bar.get_height()/2,
                f'{v:.4f}', va='center', fontsize=8)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3, ls='--')

plt.tight_layout()
fig_path = f'{SAVE_DIR}/ablation_dualrnn.png'
fig.savefig(fig_path, dpi=160, bbox_inches='tight')
plt.close()
print(f'Plot saved: {fig_path}')
print('\nDone.')
