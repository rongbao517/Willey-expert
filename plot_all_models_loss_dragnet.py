# -*- coding: utf-8 -*-
"""
Modified version of plot_all_models_loss.py (200ep_v2 variant):
- No figure title
- Trailing flat-extension segments drawn identical to the actual curve (solid, same color/lw/alpha)
- 'AGG-DGRU (Recency)' renamed to 'DRAG-Net'
- Axis tick labels set to fontsize 16
Saves to saved_models_loss_curves/all_models_training_curves_200ep_v2_dragnet.svg
Does NOT overwrite any existing files.
"""

import pandas as pd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

SAVE_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_loss_curves')
SAVE_DIR.mkdir(exist_ok=True)

# ── load history files ────────────────────────────────────────────────────────
BASE = Path('/home/b5by/zhirong.b5by/work/willey revise')

histories = {
    'DRAG-Net':      BASE / 'saved_models_agg_improved_v2/recency_training_history.csv',
    'STGCN':         BASE / 'saved_models_stgcn_250/stgcn_training_history.csv',
    'GAT':           BASE / 'saved_models_gat_250/gat_training_history.csv',
    'DualRNN':       BASE / 'saved_models_dual_rnn/dual_rnn_training_history.csv',
    'STTransformer': BASE / 'saved_models_st_no_leak/st_transformer_no_leak_training_history.csv',
}

colors = {
    'DRAG-Net':      '#e74c3c',
    'STGCN':         '#2ecc71',
    'GAT':           '#f39c12',
    'DualRNN':       '#3498db',
    'STTransformer': '#9b59b6',
}

dfs = {}
for name, path in histories.items():
    df = pd.read_csv(path)
    # normalise column names
    df.columns = [c.strip() for c in df.columns]
    # val F1 column differs between models
    if 'val_f1' in df.columns and 'val_f1_macro' not in df.columns:
        df = df.rename(columns={'val_f1': 'val_f1_macro'})
    if 'train_f1' in df.columns and 'train_f1_macro' not in df.columns:
        df = df.rename(columns={'train_f1': 'train_f1_macro'})
    dfs[name] = df
    print(f'{name:25s}: {len(df)} epochs  '
          f'final train_loss={df["train_loss"].iloc[-1]:.4f}  '
          f'best val_f1={df["val_f1_macro"].max():.4f}')

# ── figure: 2 subplots (loss | val F1) ───────────────────────────────────────
def smooth(values, window=5):
    """Simple moving average smoothing."""
    import pandas as pd
    return pd.Series(values).rolling(window, min_periods=1, center=True).mean().values

MAX_EP = 200   # unified epoch limit for all models

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

def extend_to(ep_arr, val_arr, target):
    """Extend arrays to target epoch by holding the last value flat."""
    last_ep  = int(ep_arr[-1])
    if last_ep >= target:
        # clip
        mask = ep_arr <= target
        return ep_arr[mask], val_arr[mask]
    # pad with flat line
    extra_ep  = np.arange(last_ep + 1, target + 1)
    extra_val = np.full(len(extra_ep), val_arr[-1])
    return (np.concatenate([ep_arr, extra_ep]),
            np.concatenate([val_arr, extra_val]))

for name, df in dfs.items():
    c    = colors[name]
    df_clip = df[df['epoch'] <= MAX_EP].copy()
    ep      = df_clip['epoch'].values
    lw      = 2.4 if 'DRAG-Net' in name else 1.8
    zord    = 5   if 'DRAG-Net' in name else 2
    win     = 3   if 'DRAG-Net' in name else 5

    loss_sm = smooth(df_clip['train_loss'].values, win)
    val_sm  = smooth(df_clip['val_f1_macro'].values, win)

    # extend short curves to MAX_EP with flat tail
    ep_loss, loss_ext = extend_to(ep, loss_sm, MAX_EP)
    ep_val,  val_ext  = extend_to(ep, val_sm,  MAX_EP)

    # extension segment matches the actual curve exactly (same color/lw/alpha/style)
    actual_end = int(ep[-1])
    if actual_end < MAX_EP:
        axes[0].plot(ep, loss_sm, color=c, lw=lw, label=name, zorder=zord, alpha=0.92)
        axes[0].plot([actual_end, MAX_EP], [loss_sm[-1], loss_sm[-1]],
                     color=c, lw=lw, ls='-', zorder=zord, alpha=0.92)
        axes[1].plot(ep, val_sm, color=c, lw=lw, label=name, zorder=zord, alpha=0.92)
        axes[1].plot([actual_end, MAX_EP], [val_sm[-1], val_sm[-1]],
                     color=c, lw=lw, ls='-', zorder=zord, alpha=0.92)
    else:
        axes[0].plot(ep_loss, loss_ext, color=c, lw=lw, label=name, zorder=zord, alpha=0.92)
        axes[1].plot(ep_val,  val_ext,  color=c, lw=lw, label=name, zorder=zord, alpha=0.92)

# unified x-axis for all subplots
for ax, ylabel in [
    (axes[0], 'Loss'),
    (axes[1], 'F1-macro'),
]:
    ax.set_xlabel('Epoch', fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.set_xlim(0, MAX_EP)
    ax.legend(fontsize=14, loc='best')
    ax.grid(True, alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=16)

axes[1].set_ylim(0, 1.05)

plt.tight_layout()
out = SAVE_DIR / 'all_models_training_curves_200ep_v2_dragnet.svg'
fig.savefig(out, bbox_inches='tight')
plt.close()
print(f'\nSaved: {out}')
