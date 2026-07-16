import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from pathlib import Path

BASE = Path("/home/b5by/zhirong.b5by/work/willey revise")

no_leak = pd.read_csv(BASE / "saved_models_st_no_leak/st_transformer_no_leak_training_history.csv")
grid_emb = pd.read_csv(BASE / "saved_models_st_grid_embedding/st_transformer_grid_embedding_training_history.csv")

LABEL_NO   = "ST-Transformer (no node emb)"
LABEL_EMB  = "ST-Transformer (with node emb)"
C_NO  = "#2196F3"   # blue
C_EMB = "#FF5722"   # orange-red

metrics = [
    ("train_loss",          "val_loss",          "Loss",            True),
    ("train_acc",           "val_acc",           "Accuracy",        False),
    ("train_balanced_acc",  "val_balanced_acc",  "Balanced Acc",    False),
    ("train_f1_macro",      "val_f1_macro",      "F1 Macro",        False),
    ("train_f1_pos",        "val_f1_pos",        "F1 Positive",     False),
]

# val_loss doesn't exist in CSV, skip it
metrics_plot = [
    ("train_loss",          None,                "Train Loss",       True),
    ("val_acc",             None,                "Val Accuracy",     False),
    ("val_balanced_acc",    None,                "Val Balanced Acc", False),
    ("val_f1_macro",        None,                "Val F1 Macro",     False),
    ("train_acc",           "val_acc",           "Train vs Val Acc", False),
    ("train_f1_macro",      "val_f1_macro",      "Train vs Val F1",  False),
]

fig = plt.figure(figsize=(18, 12))
fig.suptitle("STTransformer Training Comparison\n(with vs without node embedding)",
             fontsize=15, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.32)
axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

panels = [
    # (title, y-axis label, [(df, col, label, color, linestyle), ...])
    (
        "Training Loss",
        "Loss",
        [
            (no_leak,  "train_loss", LABEL_NO,  C_NO,  "-"),
            (grid_emb, "train_loss", LABEL_EMB, C_EMB, "-"),
        ],
    ),
    (
        "Validation Accuracy",
        "Accuracy",
        [
            (no_leak,  "val_acc", LABEL_NO,  C_NO,  "-"),
            (grid_emb, "val_acc", LABEL_EMB, C_EMB, "-"),
        ],
    ),
    (
        "Validation Balanced Accuracy",
        "Balanced Accuracy",
        [
            (no_leak,  "val_balanced_acc", LABEL_NO,  C_NO,  "-"),
            (grid_emb, "val_balanced_acc", LABEL_EMB, C_EMB, "-"),
        ],
    ),
    (
        "Validation F1 Macro",
        "F1 Score",
        [
            (no_leak,  "val_f1_macro", LABEL_NO,  C_NO,  "-"),
            (grid_emb, "val_f1_macro", LABEL_EMB, C_EMB, "-"),
        ],
    ),
    (
        "Train vs Val Accuracy (no node emb vs with node emb)",
        "Accuracy",
        [
            (no_leak,  "train_acc", f"Train – {LABEL_NO}",  C_NO,  "--"),
            (no_leak,  "val_acc",   f"Val   – {LABEL_NO}",  C_NO,  "-"),
            (grid_emb, "train_acc", f"Train – {LABEL_EMB}", C_EMB, "--"),
            (grid_emb, "val_acc",   f"Val   – {LABEL_EMB}", C_EMB, "-"),
        ],
    ),
    (
        "Train vs Val F1 Macro",
        "F1 Score",
        [
            (no_leak,  "train_f1_macro", f"Train – {LABEL_NO}",  C_NO,  "--"),
            (no_leak,  "val_f1_macro",   f"Val   – {LABEL_NO}",  C_NO,  "-"),
            (grid_emb, "train_f1_macro", f"Train – {LABEL_EMB}", C_EMB, "--"),
            (grid_emb, "val_f1_macro",   f"Val   – {LABEL_EMB}", C_EMB, "-"),
        ],
    ),
]

for ax, (title, ylabel, series) in zip(axes, panels):
    for df, col, lbl, color, ls in series:
        ax.plot(df["epoch"], df[col], label=lbl, color=color,
                linestyle=ls, linewidth=1.6, alpha=0.85)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.tick_params(labelsize=8)

    # annotate best val metric (not for loss panel)
    for df, col, lbl, color, ls in series:
        if ls == "-" and "Loss" not in ylabel and "Train" not in lbl:
            best_idx = df[col].idxmax()
            best_val = df[col].iloc[best_idx]
            best_ep  = df["epoch"].iloc[best_idx]
            ax.axvline(best_ep, color=color, linestyle=":", linewidth=0.8, alpha=0.6)
            ax.annotate(f"{best_val:.3f}@ep{best_ep}",
                        xy=(best_ep, best_val),
                        xytext=(5, -12), textcoords="offset points",
                        fontsize=6.5, color=color)

out_path = BASE / "st_transformer_training_comparison.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path}")
plt.close()
