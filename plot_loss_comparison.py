"""
Plot training loss and macro-F1 comparison between DualRNN and AGG-DGRU.
Output figures are saved to the same directory as this script.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
DUAL_CSV = BASE / "dual_rnn_training_history.csv"
AGG_CSV  = BASE / "saved_models" / "agg_dgru_training_history.csv"
OUT_DIR  = BASE / "loss_comparison_figs"
OUT_DIR.mkdir(exist_ok=True)

# ── load ───────────────────────────────────────────────────────────────────
dual = pd.read_csv(DUAL_CSV)
agg  = pd.read_csv(AGG_CSV)

# ── style ──────────────────────────────────────────────────────────────────
DUAL_COLOR = "#E07B54"   # warm orange  → DualRNN
AGG_COLOR  = "#4A90D9"   # cool blue    → AGG-DGRU
ALPHA_TRAIN = 1.0
ALPHA_VAL   = 0.55
LW = 1.8
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

# ══════════════════════════════════════════════════════════════════════════
# Figure 1 – Training Loss Curves (side-by-side subplots, shared y-scale)
# ══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
fig.suptitle("Training Loss Comparison", fontsize=14, fontweight="bold", y=1.01)

for ax, df, color, title, label in [
    (axes[0], dual, DUAL_COLOR, "DualRNN (Baseline)\n15 epochs", "DualRNN"),
    (axes[1], agg,  AGG_COLOR,  "AGG-DGRU (Proposed)\n200 epochs", "AGG-DGRU"),
]:
    ax.plot(df["epoch"], df["train_loss"], color=color, lw=LW, label="Train Loss")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=9)
    ax.set_xlim(left=1)

plt.tight_layout()
p1 = OUT_DIR / "fig1_loss_sidebyside.png"
fig.savefig(p1, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {p1}")

# ══════════════════════════════════════════════════════════════════════════
# Figure 2 – Normalised epoch comparison (both on [0,1] epoch axis)
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.set_title("Training Loss – Normalised Epoch Axis", fontsize=13, fontweight="bold")

for df, color, label in [
    (dual, DUAL_COLOR, "DualRNN"),
    (agg,  AGG_COLOR,  "AGG-DGRU"),
]:
    x_norm = (df["epoch"] - 1) / (len(df) - 1)   # 0 → 1
    ax.plot(x_norm, df["train_loss"], color=color, lw=LW, label=label)

ax.set_xlabel("Training Progress (0 = start, 1 = final epoch)")
ax.set_ylabel("Loss")
ax.legend(fontsize=10)
ax.set_xlim(0, 1)
plt.tight_layout()
p2 = OUT_DIR / "fig2_loss_normalised_epoch.png"
fig.savefig(p2, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {p2}")

# ══════════════════════════════════════════════════════════════════════════
# Figure 3 – Train & Val Macro-F1 (2×2 grid)
# ══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Train / Validation Macro-F1 Comparison", fontsize=14, fontweight="bold")

pairs = [
    # (ax,        df,   color,       title)
    (axes[0, 0], dual, DUAL_COLOR,  "DualRNN – Train Macro-F1"),
    (axes[0, 1], dual, DUAL_COLOR,  "DualRNN – Val Macro-F1"),
    (axes[1, 0], agg,  AGG_COLOR,   "AGG-DGRU – Train Macro-F1"),
    (axes[1, 1], agg,  AGG_COLOR,   "AGG-DGRU – Val Macro-F1"),
]
col_pairs = [
    ("train_f1_macro", "train_f1_0", "train_f1_pos"),
    ("val_f1_macro",   "val_f1_0",   "val_f1_pos"),
    ("train_f1_macro", "train_f1_0", "train_f1_pos"),
    ("val_f1_macro",   "val_f1_0",   "val_f1_pos"),
]

for (ax, df, color, title), (macro, f0, f1) in zip(pairs, col_pairs):
    ax.plot(df["epoch"], df[macro], color=color,     lw=LW,          label="Macro-F1")
    ax.plot(df["epoch"], df[f0],    color=color,     lw=LW-0.4, ls="--", alpha=0.7, label="F1 class-0")
    ax.plot(df["epoch"], df[f1],    color="#888888", lw=LW-0.4, ls=":",  alpha=0.7, label="F1 class-1")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(left=1)
    ax.legend(fontsize=8)

plt.tight_layout()
p3 = OUT_DIR / "fig3_macro_f1_detail.png"
fig.savefig(p3, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {p3}")

# ══════════════════════════════════════════════════════════════════════════
# Figure 4 – Combined overview: Loss + Val Macro-F1 on dual axes
# ══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle("Loss & Validation Macro-F1 Overview", fontsize=14, fontweight="bold", y=1.01)

for ax, df, color, label, n_ep in [
    (axes[0], dual, DUAL_COLOR, "DualRNN",  15),
    (axes[1], agg,  AGG_COLOR,  "AGG-DGRU", 200),
]:
    ax2 = ax.twinx()
    l1, = ax.plot(df["epoch"], df["train_loss"],    color=color,     lw=LW,       label="Train Loss")
    l2, = ax2.plot(df["epoch"], df["val_f1_macro"], color=color,     lw=LW, ls="--", alpha=0.8, label="Val Macro-F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss",        color="black")
    ax2.set_ylabel("Val Macro-F1", color=color)
    ax2.tick_params(axis="y", labelcolor=color)
    ax2.set_ylim(0, 1.0)
    ax.set_xlim(left=1)
    ax.set_title(f"{label}  ({n_ep} epochs)", fontsize=11, fontweight="bold")
    ax.legend(handles=[l1, l2], fontsize=9, loc="upper right")

plt.tight_layout()
p4 = OUT_DIR / "fig4_loss_and_f1_overview.png"
fig.savefig(p4, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {p4}")

# ══════════════════════════════════════════════════════════════════════════
# Figure 5 – Direct val macro-F1 overlay (same axes, normalised epoch)
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.set_title("Val Macro-F1 – Normalised Epoch Axis", fontsize=13, fontweight="bold")

for df, color, label in [
    (dual, DUAL_COLOR, "DualRNN"),
    (agg,  AGG_COLOR,  "AGG-DGRU"),
]:
    x_norm = (df["epoch"] - 1) / (len(df) - 1)
    ax.plot(x_norm, df["val_f1_macro"], color=color, lw=LW, label=label)
    best_idx = df["val_f1_macro"].idxmax()
    ax.scatter(x_norm[best_idx], df["val_f1_macro"][best_idx],
               color=color, s=60, zorder=5,
               label=f"{label} best = {df['val_f1_macro'][best_idx]:.4f}")

ax.set_xlabel("Training Progress (0 = start, 1 = final epoch)")
ax.set_ylabel("Val Macro-F1")
ax.legend(fontsize=9)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.0)
plt.tight_layout()
p5 = OUT_DIR / "fig5_val_f1_normalised.png"
fig.savefig(p5, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {p5}")

print("\nAll figures saved to:", OUT_DIR)
