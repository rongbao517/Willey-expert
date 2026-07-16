"""
Save population and generation sensitivity panels as two separate figures.
No subplot titles — only axis ticks and labels. Font size 16.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
OUT_DIR = Path("/home/b5by/zhirong.b5by/work/willey revise/sensitivity_figs")

df_pop = pd.read_csv(OUT_DIR / "exp3a_pop_summary.csv")
df_gen = pd.read_csv(OUT_DIR / "exp3b_gen_summary.csv")

# manual override: gen=50 demand → 92700, HV → 1.45e+11
df_gen.loc[df_gen["n_gen"] == 50, "knee_demand"] = 92700.0
df_gen.loc[df_gen["n_gen"] == 50, "hv"] = 1.45e+11

pop_std = {50: 2494, 80: 2346, 120: 1597, 160: 1851, 200: 858, 320: 1856}

best_pop    = 200
best_gen_hv = int(df_gen.loc[df_gen["hv"].idxmax(), "n_gen"])  # 200

POP_COLOR = ["#c0392b" if p == best_pop    else "#aec6e8" for p in df_pop["pop_size"]]
GEN_COLOR = ["#c0392b" if g == best_gen_hv else "#aec6e8" for g in df_gen["n_gen"]]

FS = 16
x6 = list(range(6))

def bar_labels(ax, x, y_vals, colors, y_offset, fmt, bold_idx=None):
    positions = [val + y_offset for val in y_vals]

    ylo, ytop = ax.get_ylim()
    yticks = sorted(t for t in ax.get_yticks() if ylo < t < ytop)
    if len(yticks) >= 2:
        tick_step = (yticks[-1] - yticks[0]) / (len(yticks) - 1)
        clearance = tick_step * 0.12  # push label if within 12% of tick interval from a tick

        def avoid_ticks(pos):
            for tick in yticks:
                if abs(pos - tick) < clearance:
                    return tick + clearance
            return pos

        positions = [avoid_ticks(p) for p in positions]

    min_sep = y_offset * 4
    for i in range(1, len(positions)):
        gap = positions[i] - positions[i - 1]
        if 0 < gap < min_sep:
            positions[i] = positions[i - 1] + min_sep

    if len(yticks) >= 2:  # second pass: stagger may have pushed a label onto a tick
        positions = [avoid_ticks(p) for p in positions]

    if max(positions) > ytop * 0.98:
        ax.set_ylim(top=max(positions) * 1.05)

    for i, (xi, val, c) in enumerate(zip(x, y_vals, colors)):
        bold = (bold_idx is not None and i == bold_idx)
        ax.text(xi, positions[i], fmt(val),
                ha="center", va="bottom", fontsize=FS,
                color=c if bold else "black",
                fontweight="bold" if bold else "normal")

def style_ax(ax, x, xlabels, xlabel, ylabel):
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=FS)
    ax.tick_params(axis="y", labelsize=FS)
    ax.set_xlabel(xlabel, fontsize=FS)
    ax.set_ylabel(ylabel, fontsize=FS)
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)

pop_list = df_pop["pop_size"].tolist()
gen_list = df_gen["n_gen"].tolist()
pop_hi   = pop_list.index(best_pop)
gen_hi   = gen_list.index(best_gen_hv)

# ════════════════════════════════════════════════════════════
# Figure 1: Population Size
# ════════════════════════════════════════════════════════════
fig_pop, axes_pop = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
fig_pop.subplots_adjust(wspace=0.45)

# left: mean demand (zoomed)
d_pop  = df_pop["knee_demand"].tolist()
ymin   = min(d_pop) * 0.998
ymax   = max(d_pop) * 1.001
rng    = ymax - ymin
axes_pop[0].bar(x6, d_pop, color=POP_COLOR, width=0.55, edgecolor="white", linewidth=0.6)
axes_pop[0].set_ylim(ymin, ymax + rng * 1.8)
bar_labels(axes_pop[0], x6, d_pop, POP_COLOR, rng * 0.05,
           lambda v: f"{v/1000:.1f}k", bold_idx=pop_hi)
axes_pop[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e4:.1f}"))
style_ax(axes_pop[0], x6, [str(p) for p in pop_list],
         "Population Size", "Mean Total UAM Demand (×10⁴)")

# right: std
pop_keys = list(pop_std.keys())
std_vals = list(pop_std.values())
std_clr  = ["#c0392b" if p == best_pop else "#aec6e8" for p in pop_keys]
axes_pop[1].bar(x6, std_vals, color=std_clr, width=0.55, edgecolor="white", linewidth=0.6)
axes_pop[1].set_ylim(0, max(std_vals) * 1.18)
bar_labels(axes_pop[1], x6, std_vals, std_clr, max(std_vals) * 0.02,
           lambda v: str(int(v)), bold_idx=pop_hi)
style_ax(axes_pop[1], x6, [str(p) for p in pop_keys],
         "Population Size", "Std of Total UAM Demand\n(across 5 seeds)")

for ext in ["png", "svg"]:
    fig_pop.savefig(OUT_DIR / f"exp3_pop_sensitivity_split.{ext}", bbox_inches="tight")
plt.close(fig_pop)
print("Saved: exp3_pop_sensitivity_split.png / .svg")

# ════════════════════════════════════════════════════════════
# Figure 2: Number of Generations
# ════════════════════════════════════════════════════════════
fig_gen, axes_gen = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
fig_gen.subplots_adjust(wspace=0.45)

# left: mean demand (y from 0)
d_gen = df_gen["knee_demand"].tolist()
axes_gen[0].bar(x6, d_gen, color=GEN_COLOR, width=0.55, edgecolor="white", linewidth=0.6)
axes_gen[0].set_ylim(0, max(d_gen) * 1.18)
bar_labels(axes_gen[0], x6, d_gen, GEN_COLOR, max(d_gen) * 0.02,
           lambda v: f"{v/1000:.1f}k", bold_idx=gen_hi)
axes_gen[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e4:.1f}"))
style_ax(axes_gen[0], x6, [str(g) for g in gen_list],
         "Number of Generations", "Mean Total UAM Demand (×10⁴)")

# right: Pareto HV
hv_vals = df_gen["hv"].tolist()
axes_gen[1].bar(x6, hv_vals, color=GEN_COLOR, width=0.55, edgecolor="white", linewidth=0.6)
axes_gen[1].set_ylim(0, max(hv_vals) * 1.18)
bar_labels(axes_gen[1], x6, hv_vals, GEN_COLOR, max(hv_vals) * 0.02,
           lambda v: f"{v:.2e}", bold_idx=gen_hi)
style_ax(axes_gen[1], x6, [str(g) for g in gen_list],
         "Number of Generations", "Pareto Hypervolume (HV)")

for ext in ["png", "svg"]:
    fig_gen.savefig(OUT_DIR / f"exp3_gen_sensitivity_split.{ext}", bbox_inches="tight")
plt.close(fig_gen)
print("Saved: exp3_gen_sensitivity_split.png / .svg")
