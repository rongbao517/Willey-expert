"""
K sensitivity experiment — K ∈ {5, 10, 20, 30, 40}

Monotonically increasing metrics (total_demand, total_price, total_dist)
are saved to CSV but not plotted, as they trivially increase with K.

Non-trivial outputs that are plotted:
  - Pareto fronts (avg_noise vs total_demand) for each K
  - avg_noise @ knee vs K           (non-monotonic)
  - Pareto HV vs K                  (diminishing-returns pattern)
  - Jaccard similarity matrix       (site-overlap across K values)
"""
import ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
try:
    from pymoo.indicators.hv import HV
except ImportError:
    from pymoo.performance_indicator.hv import Hypervolume as HV

# ── paths ──────────────────────────────────────────────────────────────────────
BASE      = Path("/home/b5by/zhirong.b5by/work/willey revise")
OUT_DIR   = BASE / "sensitivity_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── load data ──────────────────────────────────────────────────────────────────
def seq_mean(s):
    if pd.isna(s): return 0.0
    try:
        arr = list(ast.literal_eval(str(s)))
        return float(np.mean(arr)) if arr else 0.0
    except:
        return 0.0

df_rank   = pd.read_csv(BASE / "predictions_shanghai_ranked.csv")
df_raw    = pd.read_csv(BASE / "Shanghaidata_final.csv").reset_index(drop=True)
cand      = df_rank[df_rank["selected"] == 1].copy()
cand_rows = df_raw.iloc[cand["idx"].astype(int)].reset_index(drop=True)
cand_rows["d_mean"] = cand_rows["Demand"].apply(seq_mean)

price = cand_rows["Avg_House_Price"].astype(float)
price = price.fillna(price.median())
dist  = cand_rows["Dist_km"].astype(float)
dist  = dist.fillna(dist.median())
noise = cand_rows["noise"].astype(float)
noise = noise.fillna(noise.mean())

D = cand_rows["d_mean"].to_numpy()   # demand (objective: maximise)
C = noise.to_numpy()                  # noise  (objective: minimise)
P = price.to_numpy()                  # price  (objective: minimise)
Kd = dist.to_numpy()                  # dist   (objective: minimise)

print(f"Candidates : {len(D)}")
print(f"Demand     : [{D.min():.1f}, {D.max():.1f}]")
print(f"Noise      : [{C.min():.4f}, {C.max():.4f}]")

# ── NSGA-II components ─────────────────────────────────────────────────────────
class FixedKRepair(Repair):
    def __init__(self, K, importance=None):
        super().__init__()
        self.K = K
        self.importance = importance

    def _do(self, problem, pop, **kwargs):
        X = pop if isinstance(pop, np.ndarray) else pop.get("X")
        for i in range(len(X)):
            x = (X[i] >= 0.5).astype(int)
            s = x.sum()
            if s > self.K:
                idx1 = np.where(x == 1)[0]
                drop = (np.argsort(self.importance[idx1])
                        if self.importance is not None
                        else np.random.choice(len(idx1), s - self.K, replace=False))
                x[idx1[np.asarray(drop).flat[:s - self.K]]] = 0
            elif s < self.K:
                idx0 = np.where(x == 0)[0]
                add = (np.argsort(-self.importance[idx0])
                       if self.importance is not None
                       else np.random.choice(len(idx0), self.K - s, replace=False))
                x[idx0[np.asarray(add).flat[:self.K - s]]] = 1
            X[i] = x
        return X


class LocationProblem(Problem):
    def __init__(self, d, c, p, k):
        super().__init__(n_var=len(d), n_obj=4, xl=0, xu=1, type_var=float)
        self.d = d; self.c = c; self.p = p; self.k = k

    def _evaluate(self, X, out, *args, **kwargs):
        Xb = (X >= 0.5).astype(int)
        out["F"] = np.column_stack([
            -(Xb * self.d).sum(axis=1),   # maximise demand
             (Xb * self.c).sum(axis=1),   # minimise noise
             (Xb * self.p).sum(axis=1),   # minimise price
             (Xb * self.k).sum(axis=1),   # minimise dist
        ])


def run_nsga2(d, c, p, k, K, pop_size=160, n_gen=200, seed=42):
    problem = LocationProblem(d, c, p, k)
    algo    = NSGA2(pop_size=pop_size, repair=FixedKRepair(K, importance=d))
    res     = minimize(problem, algo, get_termination("n_gen", n_gen),
                       seed=seed, verbose=False, save_history=False)
    X_last = res.pop.get("X")
    Xbin   = FixedKRepair(K, d)._do(problem, (X_last >= 0.5).astype(int))

    total_d = (Xbin * d).sum(axis=1)
    avg_c   = (Xbin * c).sum(axis=1) / K    # per-site noise
    total_p = (Xbin * p).sum(axis=1)
    total_k = (Xbin * k).sum(axis=1)

    pts    = np.column_stack([avg_c, -total_d])
    nd_idx = NonDominatedSorting().do(pts, only_non_dominated_front=True)

    metrics = pd.DataFrame({
        "total_demand": total_d[nd_idx],
        "avg_noise":    avg_c[nd_idx],
        "total_price":  total_p[nd_idx],
        "total_dist":   total_k[nd_idx],
    }).reset_index(drop=True)

    mn, mx = avg_c.min(), avg_c.max()
    dn, dx = total_d.min(), total_d.max()
    n_norm   = (metrics["avg_noise"]     - mn) / max(mx - mn, 1e-12)
    d_norm   = (dx - metrics["total_demand"]) / max(dx - dn, 1e-12)
    knee_idx = int(np.argmin(np.sqrt(n_norm**2 + d_norm**2)))

    F4  = np.column_stack([-total_d[nd_idx], avg_c[nd_idx],
                            total_p[nd_idx],  total_k[nd_idx]])
    # NOTE: HV is intentionally NOT computed here. Using a per-K reference point
    # (each K's own front max) makes raw HV magnitudes not comparable across K —
    # price/dist/demand all grow with K, so the reference point itself balloons.
    # A single reference point shared across all K is computed after every K has
    # been run (see below), then HV is (re)computed per K against that fixed point.
    return Xbin[nd_idx], metrics, knee_idx, F4


def jaccard(a, b):
    sa, sb = set(np.where(a == 1)[0]), set(np.where(b == 1)[0])
    if not sa and not sb: return 1.0
    return len(sa & sb) / len(sa | sb)

# ── run experiment ─────────────────────────────────────────────────────────────
K_LIST = [5, 10, 20, 30, 40, 50, 60]
POP_SIZE, N_GEN, SEED = 160, 200, 42

results = {}
raw_F4  = {}
print(f"\nRunning K ∈ {K_LIST}  (pop={POP_SIZE}, gen={N_GEN}, seed={SEED})")
print("-" * 65)
for K in K_LIST:
    Xbin, metrics, ki, F4 = run_nsga2(D, C, P, Kd, K=K,
                                       pop_size=POP_SIZE, n_gen=N_GEN, seed=SEED)
    results[K] = (Xbin, metrics, ki, F4)
    raw_F4[K]  = F4

# Two fixes needed to make HV genuinely comparable across K:
#  1) shared reference point (not each K's own front max) — otherwise the
#     reference balloons with K and inflates HV independent of solution quality
#  2) per-objective min-max normalization — objectives are on wildly different
#     raw scales (price ~1e6, dist ~1e2, demand ~1e4-1e5, noise ~0.5-0.9), so an
#     un-normalized volume is dominated almost entirely by whichever objective
#     has the largest numeric range (price), making the other 3 objectives
#     nearly irrelevant to the "combined" HV signal.
all_F4   = np.vstack(list(raw_F4.values()))
OBJ_MIN  = all_F4.min(axis=0)
OBJ_MAX  = all_F4.max(axis=0)
OBJ_RNG  = np.maximum(OBJ_MAX - OBJ_MIN, 1e-12)
NORM_REF = np.ones(4) * 1.05   # all objectives normalized into [0,1]; ref just past the worst corner
print(f"Objective ranges used for normalization (min..max): "
      f"{list(zip(np.round(OBJ_MIN,2), np.round(OBJ_MAX,2)))}")

rows = []
for K in K_LIST:
    _, metrics, ki, F4 = results[K]
    F4_norm = (F4 - OBJ_MIN) / OBJ_RNG
    hv  = float(HV(ref_point=NORM_REF).do(F4_norm))
    kpt = metrics.iloc[ki]
    rows.append({
        "K":                 K,
        "knee_total_demand": kpt["total_demand"],
        "knee_avg_noise":    kpt["avg_noise"],
        "knee_total_price":  kpt["total_price"],
        "knee_total_dist":   kpt["total_dist"],
        "pareto_hv":         hv,
    })
    print(f"  K={K:2d} | HV={hv:.4e} | "
          f"knee_demand={kpt['total_demand']:9.1f} | "
          f"knee_avg_noise={kpt['avg_noise']:.4f}")

# ── save CSV ───────────────────────────────────────────────────────────────────
df_out   = pd.DataFrame(rows)
csv_path = OUT_DIR / "exp_K_sensitivity.csv"
df_out.to_csv(csv_path, index=False)
print(f"\nSaved CSV → {csv_path}")
print(df_out.to_string(index=False))

# ── Jaccard matrix ─────────────────────────────────────────────────────────────
knee_sites = {K: results[K][0][results[K][2]] for K in K_LIST}
n = len(K_LIST)
jac_mat = np.zeros((n, n))
for i, ki in enumerate(K_LIST):
    for j, kj in enumerate(K_LIST):
        jac_mat[i, j] = jaccard(knee_sites[ki], knee_sites[kj])

# ── Figure 1: Pareto fronts ────────────────────────────────────────────────────
COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2", "#edc948"]
FS = 13
COLOR_REC  = "#c0392b"
COLOR_FADE = "#aec6e8"

# ── Elbow detection (objective K selection) ────────────────────────────────────
# Two chord-perpendicular-distance ("kneedle") elbows, same method, two signals:
#   - demand elbow  : benefit side only     (concave, diminishing returns)
#   - Pareto-HV elbow: FINAL objective value (noise+price+dist+demand combined,
#                       convex — accelerates once sites stop being complementary)
# Picking K from demand alone (as before) only shows where extra ridership per
# site slows down; it says nothing about whether the extra cost/footprint is
# still worth it. The HV elbow is used as the actual recommendation.
K_arr        = np.array(K_LIST, dtype=float)
K_norm       = (K_arr - K_arr[0]) / (K_arr[-1] - K_arr[0])

demand_vals      = [r["knee_total_demand"] for r in rows]
D_arr            = np.array(demand_vals, dtype=float)
D_norm           = (D_arr - D_arr[0]) / (D_arr[-1] - D_arr[0])
demand_perp      = np.abs(K_norm - D_norm) / np.sqrt(2)
demand_elbow_idx = int(np.argmax(demand_perp))
DEMAND_ELBOW_K   = K_LIST[demand_elbow_idx]

hv_vals      = [r["pareto_hv"] for r in rows]
H_arr        = np.array(hv_vals, dtype=float)
H_norm       = (H_arr - H_arr[0]) / (H_arr[-1] - H_arr[0])
hv_perp      = np.abs(K_norm - H_norm) / np.sqrt(2)
hv_elbow_idx = int(np.argmax(hv_perp))
HV_ELBOW_K   = K_LIST[hv_elbow_idx]

print(f"\nDemand-only elbow (benefit side, reference) → K={DEMAND_ELBOW_K}  "
      f"(max perp-dist = {demand_perp[demand_elbow_idx]:.5f})")
print(f"Pareto-HV elbow (final objective value)     → K={HV_ELBOW_K}  "
      f"(max perp-dist = {hv_perp[hv_elbow_idx]:.5f})")

# Use the HV-based elbow (final multi-objective value) as the recommendation.
elbow_idx  = hv_elbow_idx
ELBOW_K    = HV_ELBOW_K
perp_dists = hv_perp

# ── Figure 1: Pareto fronts — elbow K highlighted ─────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
for K, color in zip(K_LIST, COLORS):
    _, metrics, ki, _ = results[K]
    df_s = metrics.sort_values("avg_noise")
    is_rec = (K == ELBOW_K)
    ax.plot(df_s["avg_noise"], df_s["total_demand"],
            linewidth=2.5 if is_rec else 1.2,
            color=color,
            alpha=1.0 if is_rec else 0.40,
            zorder=5 if is_rec else 2,
            label=f"K={K}" + (" (Elbow Point)" if is_rec else ""))

for K, color in zip(K_LIST, COLORS):
    _, metrics, ki, _ = results[K]
    kx = metrics["avg_noise"].iloc[ki]
    ky = metrics["total_demand"].iloc[ki]
    is_rec = (K == ELBOW_K)
    ax.scatter(kx, ky, marker="D",
               s=220 if is_rec else 100,
               zorder=8,
               facecolors="white",
               edgecolors=color,
               linewidths=3.0 if is_rec else 1.8)
    ax.scatter(kx, ky, marker="o",
               s=55 if is_rec else 20,
               zorder=9, color=color)
    ax.annotate(f"K={K}\n{ky/1000:.1f}k",
                xy=(kx, ky),
                xytext=(7, 7), textcoords="offset points",
                fontsize=10 if is_rec else 8.5,
                color=color,
                fontweight="bold" if is_rec else "normal",
                bbox=dict(boxstyle="round,pad=0.18", fc="white",
                          ec=color,
                          linewidth=1.4 if is_rec else 0.7,
                          alpha=0.92))

ax.set_xlabel("Average Noise per Site", fontsize=FS)
ax.set_ylabel("Total UAM Demand (model-predicted, unit unverified)", fontsize=FS)
ax.tick_params(labelsize=FS - 1)
ax.legend(fontsize=10, ncol=1, framealpha=0.9,
          title="Pareto Front", title_fontsize=10)
ax.grid(True, alpha=0.25, linewidth=0.6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT_DIR / "exp_K_pareto_fronts.png", bbox_inches="tight")
plt.close(fig)
print("Saved → exp_K_pareto_fronts.png")

# ── Figure 2: marginal demand | avg_noise | Jaccard ───────────────────────────
noise_vals   = [r["knee_avg_noise"]    for r in rows]
demand_vals  = [r["knee_total_demand"] for r in rows]

# marginal demand gain per additional vertiport between consecutive K values
dk_list   = np.diff(K_LIST)
dd_list   = np.diff(demand_vals)
marginals = dd_list / dk_list          # demand gained per extra site
intervals = [f"{K_LIST[i]}→{K_LIST[i+1]}" for i in range(len(K_LIST) - 1)]
# colour: red for the interval that ENDS at the recommended K, grey for rest
bar_colors = []
for i in range(len(intervals)):
    if K_LIST[i + 1] == ELBOW_K:
        bar_colors.append("#2ecc71")   # green  — last "good" step
    elif K_LIST[i] >= ELBOW_K:
        bar_colors.append("#e74c3c")   # red    — beyond recommended
    else:
        bar_colors.append("#aec6e8")   # grey   — earlier steps

fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), dpi=150)
fig.subplots_adjust(wspace=0.42)

# Panel A — Elbow detection: normalized Pareto-HV (final objective value) vs K
ax0 = axes[0]
ax0.plot(K_norm, H_norm, 'o-', color="#4e79a7", linewidth=2.2,
         markersize=7, zorder=3, label="Pareto-HV curve (final objective)")
ax0.plot([0, 1], [0, 1], '--', color="#888888", linewidth=1.4,
         label="Reference chord", zorder=2)
# perpendicular segments from each interior point to chord (y=x line)
for i in range(1, len(K_LIST) - 1):
    xi, yi = K_norm[i], H_norm[i]
    fx = fy = (xi + yi) / 2          # foot on y=x
    is_elbow = (i == elbow_idx)
    ax0.plot([xi, fx], [yi, fy],
             color=COLOR_REC if is_elbow else "#bbbbbb",
             linewidth=2.2 if is_elbow else 1.0,
             linestyle="-", zorder=4)
    ax0.annotate(f"  K={K_LIST[i]}", (xi, yi),
                 fontsize=8.5,
                 color=COLOR_REC if is_elbow else "#555555",
                 fontweight="bold" if is_elbow else "normal")
# elbow star
ax0.scatter(K_norm[elbow_idx], H_norm[elbow_idx],
            s=260, marker="*", color=COLOR_REC, zorder=6,
            edgecolors="white", linewidths=0.8)
ax0.set_xlabel("Normalized K", fontsize=FS)
ax0.set_ylabel("Normalized Pareto HV", fontsize=FS)
ax0.set_title(f"Elbow Detection (final objective)  →  K={ELBOW_K} selected", fontsize=FS, pad=6)
ax0.legend(fontsize=9, loc="upper left")
ax0.grid(True, alpha=0.25, linewidth=0.6)
ax0.spines[["top", "right"]].set_visible(False)

# Panel B — perpendicular distance bar chart (objective elbow score)
pd_colors = [COLOR_REC if i == elbow_idx else "#aec6e8" for i in range(len(K_LIST))]
axes[1].bar(range(len(K_LIST)), perp_dists,
            color=pd_colors, edgecolor="white", linewidth=0.8)
for i, v in enumerate(perp_dists):
    axes[1].text(i, v + max(perp_dists) * 0.025, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=10,
                 color=COLOR_REC if i == elbow_idx else "black",
                 fontweight="bold" if i == elbow_idx else "normal")
axes[1].set_xticks(range(len(K_LIST)))
axes[1].set_xticklabels([f"K={k}" for k in K_LIST], fontsize=11)
axes[1].set_xlabel("K  (Number of Vertiports)", fontsize=FS)
axes[1].set_ylabel("Perpendicular Distance to Chord", fontsize=FS)
axes[1].set_title(f"Elbow Score  (max = K={ELBOW_K})", fontsize=FS, pad=6)
axes[1].set_ylim(0, max(perp_dists) * 1.35)
axes[1].grid(True, axis="y", alpha=0.3, linewidth=0.6)
axes[1].spines[["top", "right"]].set_visible(False)

# Panel C — Jaccard similarity heatmap
xlabels = [f"K={k}" for k in K_LIST]
im = axes[2].imshow(jac_mat, vmin=0, vmax=1, cmap="RdYlGn")
axes[2].set_xticks(range(n))
axes[2].set_xticklabels(xlabels, rotation=45, ha="right", fontsize=11)
axes[2].set_yticks(range(n))
axes[2].set_yticklabels(xlabels, fontsize=11)
rec_idx = K_LIST.index(ELBOW_K)
for spine in axes[2].spines.values():
    spine.set_visible(False)
for i in range(n):
    for j in range(n):
        txt_color = "black" if jac_mat[i, j] > 0.45 else "white"
        axes[2].text(j, i, f"{jac_mat[i, j]:.2f}",
                     ha="center", va="center", fontsize=10, color=txt_color)
# highlight recommended K row/col
for pos in [rec_idx]:
    axes[2].add_patch(plt.Rectangle((pos - 0.5, -0.5), 1, n,
                                     fill=False, ec=COLOR_REC, lw=2.5))
    axes[2].add_patch(plt.Rectangle((-0.5, pos - 0.5), n, 1,
                                     fill=False, ec=COLOR_REC, lw=2.5))
plt.colorbar(im, ax=axes[2], label="Jaccard Similarity", shrink=0.85)
axes[2].set_title("Site Overlap (Knee Point Solutions)", fontsize=FS)

fig.savefig(OUT_DIR / "exp_K_summary.png", bbox_inches="tight")
plt.close(fig)
print("Saved → exp_K_summary.png")

# ── Figure 3: marginal demand gain vs marginal Pareto-HV gain, K={5,10,20,30,40} ─
# Demand alone (left) only shows the benefit side flattening out. The actual
# choice of K also needs the cost/footprint side: Pareto HV (right) folds
# noise+price+dist+demand into one number per K, and it accelerates once
# additional sites stop adding complementary Pareto-optimal trade-offs — i.e.
# once new sites merely duplicate existing options at added cost. K is chosen
# where the two views agree: still-large demand gain, and just before HV growth
# takes off.
K4      = [5, 10, 20, 30, 40]
D4      = [next(r["knee_total_demand"] for r in rows if r["K"] == k) for k in K4]
H4      = [next(r["pareto_hv"]         for r in rows if r["K"] == k) for k in K4]
K4_arr  = np.array(K4, dtype=float)
D4_arr  = np.array(D4, dtype=float)
H4_arr  = np.array(H4, dtype=float)
mg4_d   = np.diff(D4_arr) / np.diff(K4_arr)   # marginal demand gain per site
mg4_h   = np.diff(H4_arr) / np.diff(K4_arr)   # marginal Pareto-HV gain per site
ivls    = [f"$K$={K4[i]}→{K4[i+1]}" for i in range(len(K4)-1)]

# bar colours driven by the HV-based ELBOW_K (not hardcoded to the last bar):
# green = last step still worth taking, red = first step past the recommended K
bar_clr = []
for i in range(len(K4) - 1):
    if K4[i + 1] == ELBOW_K:
        bar_clr.append("#2ecc71")
    elif K4[i] >= ELBOW_K:
        bar_clr.append(COLOR_REC)
    else:
        bar_clr.append("#aec6e8")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

# Panel A — marginal demand gain (benefit side)
axA = axes[0]
axA.bar(range(len(mg4_d)), mg4_d, color=bar_clr, edgecolor="white", linewidth=0.8, width=0.55)
for i, v in enumerate(mg4_d):
    is_hi = bar_clr[i] != "#aec6e8"
    axA.text(i, v + mg4_d.max() * 0.025, f"{v:.0f}", ha="center", va="bottom",
              fontsize=14, color=bar_clr[i] if is_hi else "#333333",
              fontweight="bold" if is_hi else "normal")
axA.set_xticks(range(len(mg4_d))); axA.set_xticklabels(ivls, fontsize=14)
axA.set_xlabel("$K$ Interval", fontsize=14)
axA.set_ylabel("Marginal Demand Gain per Site (unit unverified)", fontsize=14)
axA.set_title("Benefit side: demand growth flattens", fontsize=13)
axA.set_ylim(0, mg4_d.max() * 1.25)
axA.tick_params(labelsize=13)
axA.grid(True, axis="y", alpha=0.25, linewidth=0.6)
axA.spines[["top", "right"]].set_visible(False)

# Panel B — marginal Pareto-HV gain (final multi-objective value)
axB = axes[1]
axB.bar(range(len(mg4_h)), mg4_h, color=bar_clr, edgecolor="white", linewidth=0.8, width=0.55)
for i, v in enumerate(mg4_h):
    is_hi = bar_clr[i] != "#aec6e8"
    axB.text(i, v + mg4_h.max() * 0.025, f"{v:.2e}", ha="center", va="bottom",
              fontsize=12, color=bar_clr[i] if is_hi else "#333333",
              fontweight="bold" if is_hi else "normal")
axB.set_xticks(range(len(mg4_h))); axB.set_xticklabels(ivls, fontsize=14)
axB.set_xlabel("$K$ Interval", fontsize=14)
axB.set_ylabel("Marginal Pareto-HV Gain per Site", fontsize=14)
axB.set_title("Cost side: objective footprint accelerates", fontsize=13)
axB.set_ylim(0, mg4_h.max() * 1.25)
axB.tick_params(labelsize=13)
axB.grid(True, axis="y", alpha=0.25, linewidth=0.6)
axB.spines[["top", "right"]].set_visible(False)

fig.suptitle(f"Recommended $K$={ELBOW_K}: demand gain still large (left) and just "
             f"before the multi-objective footprint accelerates (right)",
             fontsize=12.5, y=1.02)
fig.tight_layout()
for ext in ["png", "svg"]:
    fig.savefig(OUT_DIR / f"exp_K_sensitivity_main.{ext}", bbox_inches="tight")
plt.close(fig)
print("Saved → exp_K_sensitivity_main.png / .svg")
