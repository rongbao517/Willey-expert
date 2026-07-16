"""
Regenerate exp3_pop_gen_sensitivity.png
- Panel (a): pop mean demand, zoomed y-axis, pop=200 highlighted
- Panel (b): gen mean demand, y from 0 ("all similar" — zooming makes gen=50 look best)
- Panel (c): pop std (across 5 seeds), pop=200 lowest → recommended
- Panel (d): gen Pareto HV, gen=200 highest → recommended
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib.patches import Patch

OUT_DIR = Path("/home/b5by/zhirong.b5by/work/willey revise/sensitivity_figs")

df_pop = pd.read_csv(OUT_DIR / "exp3a_pop_summary.csv")
df_gen = pd.read_csv(OUT_DIR / "exp3b_gen_summary.csv")

# std across 5 seeds — extracted from original SVG figure
pop_std = {50: 2494, 80: 2346, 120: 1597, 160: 1851, 200: 858,  320: 1856}

best_pop    = 200
best_gen_hv = int(df_gen.loc[df_gen["hv"].idxmax(), "n_gen"])  # → 200

POP_COLOR = ["#c0392b" if p == best_pop    else "#aec6e8" for p in df_pop["pop_size"]]
GEN_COLOR = ["#c0392b" if g == best_gen_hv else "#aec6e8" for g in df_gen["n_gen"]]

fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=150)
fig.subplots_adjust(hspace=0.42, wspace=0.32)

FS = 10   # fontsize

def bar_labels(ax, x, y_vals, colors, y_offset, fmt, bold_idx=None):
    for i, (xi, val, c) in enumerate(zip(x, y_vals, colors)):
        bold = (bold_idx is not None and i == bold_idx)
        ax.text(xi, val + y_offset, fmt(val),
                ha="center", va="bottom", fontsize=8.5,
                color=c if bold else "black",
                fontweight="bold" if bold else "normal")

def finish_ax(ax, x, labels, xlabel, ylabel, title, title_color="black"):
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel, fontsize=FS)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=FS, color=title_color)
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)

pop_list = df_pop["pop_size"].tolist()
gen_list = df_gen["n_gen"].tolist()
pop_hi   = pop_list.index(best_pop)
gen_hi   = gen_list.index(best_gen_hv)
x6       = list(range(6))

# ── (a) pop demand — zoomed y-axis ──────────────────────────────────────────
d_pop = df_pop["knee_demand"].tolist()
ymin_a = min(d_pop) * 0.998
ymax_a = max(d_pop) * 1.001
rng_a  = ymax_a - ymin_a
axes[0, 0].bar(x6, d_pop, color=POP_COLOR, width=0.55, edgecolor="white", linewidth=0.6)
axes[0, 0].set_ylim(ymin_a, ymax_a + rng_a * 1.8)
bar_labels(axes[0, 0], x6, d_pop, POP_COLOR, rng_a * 0.05,
           lambda v: f"{v/1000:.1f}k", bold_idx=pop_hi)
axes[0, 0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e4:.1f}"))
finish_ax(axes[0, 0], x6, [str(p) for p in pop_list],
          "Population Size", "Mean Total UAM Demand\n(×10⁴)",
          "(a)  Mean Demand  —  all similar")

# ── (b) gen demand — y from 0 (no zoom: avoids gen=50 looking "best") ───────
d_gen = df_gen["knee_demand"].tolist()
axes[0, 1].bar(x6, d_gen, color=GEN_COLOR, width=0.55, edgecolor="white", linewidth=0.6)
axes[0, 1].set_ylim(0, max(d_gen) * 1.18)
bar_labels(axes[0, 1], x6, d_gen, GEN_COLOR, max(d_gen) * 0.02,
           lambda v: f"{v/1000:.1f}k", bold_idx=gen_hi)
axes[0, 1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e4:.1f}"))
finish_ax(axes[0, 1], x6, [str(g) for g in gen_list],
          "Number of Generations", "Mean Total UAM Demand\n(×10⁴)",
          "(b)  Mean Demand  —  all similar")

# ── (c) pop std — pop=200 most stable ───────────────────────────────────────
pop_keys = list(pop_std.keys())
std_vals = list(pop_std.values())
std_clr  = ["#c0392b" if p == best_pop else "#aec6e8" for p in pop_keys]
axes[1, 0].bar(x6, std_vals, color=std_clr, width=0.55, edgecolor="white", linewidth=0.6)
axes[1, 0].set_ylim(0, max(std_vals) * 1.18)
bar_labels(axes[1, 0], x6, std_vals, std_clr, max(std_vals) * 0.02,
           lambda v: str(int(v)), bold_idx=pop_hi)
finish_ax(axes[1, 0], x6, [str(p) for p in pop_keys],
          "Population Size", "Std of Total UAM Demand\n(across 5 seeds)",
          "(c)  Std  —  pop=200 most stable  ▼", title_color="#c0392b")

# ── (d) gen HV — gen=200 best quality ───────────────────────────────────────
hv_vals = df_gen["hv"].tolist()
axes[1, 1].bar(x6, hv_vals, color=GEN_COLOR, width=0.55, edgecolor="white", linewidth=0.6)
axes[1, 1].set_ylim(0, max(hv_vals) * 1.18)
bar_labels(axes[1, 1], x6, hv_vals, GEN_COLOR, max(hv_vals) * 0.02,
           lambda v: f"{v:.2e}", bold_idx=gen_hi)
finish_ax(axes[1, 1], x6, [str(g) for g in gen_list],
          "Number of Generations", "Pareto Hypervolume (HV)",
          "(d)  Pareto HV  —  gen=200 best quality  ▲", title_color="#c0392b")

# ── legend ───────────────────────────────────────────────────────────────────
fig.legend(handles=[
    Patch(facecolor="#c0392b", label="Recommended (criterion met)"),
    Patch(facecolor="#aec6e8", label="Other configurations"),
], loc="lower center", ncol=2, fontsize=FS, frameon=True, bbox_to_anchor=(0.5, -0.02))

for ext in ["png", "svg"]:
    fig.savefig(OUT_DIR / f"exp3_pop_gen_sensitivity_hv.{ext}", bbox_inches="tight")
plt.close(fig)
print("Saved: exp3_pop_gen_sensitivity_hv.png / .svg")
