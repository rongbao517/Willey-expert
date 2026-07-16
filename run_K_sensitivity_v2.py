"""
K sensitivity experiment v2 — K ∈ {5, 10, 20, 30, 40, 50, 60}

Fixes two flaws found in the v1 pipeline (run_K_sensitivity.py):
  1) Pareto HV used a per-K reference point (each K's own front max), which
     made raw HV magnitudes NOT comparable across K — the reference balloons
     with K, inflating HV independent of actual solution quality.
  2) HV was computed on RAW objective scales. price (~1e6) completely
     dominates a raw hypervolume over noise (~0.5-0.9), demand (~1e4-1e5),
     dist (~1e2) — the "combined 4-objective" HV was in practice almost pure
     price signal.

Fix: a single reference point shared across ALL K, computed AFTER every K has
been run, on objectives that are first min-max normalized (using the global
min/max across all K's fronts) so every objective contributes on equal
footing.

Consequence: once fixed, Pareto-HV(K) is NOT monotonically increasing/
accelerating — it is a single-peaked (unimodal) curve that peaks around
K=20 and declines for larger K. The chord-perpendicular-distance ("elbow")
method used in v1 assumes a roughly monotonic curve moving from low-left to
high-right; it is the wrong tool for a unimodal curve and produces a
nonsensical plot (negative normalized values) if applied here. For a
unimodal curve the correct criterion is simply the argmax.

This script writes ALL outputs under a "_v2" suffix so it does not overwrite
the original v1 figures/CSV — the two are meant to be compared side by side,
not to replace one another silently.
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
SUFFIX    = "_v2"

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

# Shared reference point + per-objective normalization (see module docstring).
all_F4   = np.vstack(list(raw_F4.values()))
OBJ_MIN  = all_F4.min(axis=0)
OBJ_MAX  = all_F4.max(axis=0)
OBJ_RNG  = np.maximum(OBJ_MAX - OBJ_MIN, 1e-12)
NORM_REF = np.ones(4) * 1.05
print(f"Objective ranges used for normalization (min..max): "
      f"{list(zip(np.round(OBJ_MIN, 2), np.round(OBJ_MAX, 2)))}")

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
        "pareto_hv_norm":    hv,
    })
    print(f"  K={K:2d} | HV(norm)={hv:.4f} | "
          f"knee_demand={kpt['total_demand']:9.1f} | "
          f"knee_avg_noise={kpt['avg_noise']:.4f}")

# ── save CSV ───────────────────────────────────────────────────────────────────
df_out   = pd.DataFrame(rows)
csv_path = OUT_DIR / f"exp_K_sensitivity{SUFFIX}.csv"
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

# ── K selection ────────────────────────────────────────────────────────────────
COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2", "#edc948"]
FS = 13
COLOR_REC  = "#c0392b"
COLOR_PEAK = "#c0392b"

# Demand-only elbow: demand IS monotonic (concave, diminishing returns), so the
# chord-perpendicular-distance ("kneedle") method is the right tool here.
K_arr   = np.array(K_LIST, dtype=float)
K_norm  = (K_arr - K_arr[0]) / (K_arr[-1] - K_arr[0])
demand_vals = [r["knee_total_demand"] for r in rows]
D_arr   = np.array(demand_vals, dtype=float)
D_norm  = (D_arr - D_arr[0]) / (D_arr[-1] - D_arr[0])
demand_perp      = np.abs(K_norm - D_norm) / np.sqrt(2)
demand_elbow_idx = int(np.argmax(demand_perp))
DEMAND_ELBOW_K   = K_LIST[demand_elbow_idx]

# Pareto-HV: NOT monotonic once fairly computed (single-peaked) — argmax is the
# correct criterion, not a chord elbow.
hv_vals   = [r["pareto_hv_norm"] for r in rows]
H_arr     = np.array(hv_vals, dtype=float)
hv_peak_idx = int(np.argmax(H_arr))
HV_PEAK_K   = K_LIST[hv_peak_idx]

print(f"\nDemand-only elbow (benefit side, reference) → K={DEMAND_ELBOW_K}  "
      f"(max perp-dist = {demand_perp[demand_elbow_idx]:.5f})")
print(f"Pareto-HV peak (final objective value, argmax) → K={HV_PEAK_K}  "
      f"(HV = {H_arr[hv_peak_idx]:.4f})")
if DEMAND_ELBOW_K != HV_PEAK_K:
    print(f"NOTE: the two signals disagree (demand says {DEMAND_ELBOW_K}, "
          f"HV says {HV_PEAK_K}) — this is reported as-is, not reconciled.")

ELBOW_K = HV_PEAK_K   # recommendation = the properly-computed multi-objective optimum

# ── Figure 1: Pareto fronts — HV-peak K highlighted ───────────────────────────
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
            label=f"K={K}" + (" (Pareto-HV peak)" if is_rec else ""))

for K, color in zip(K_LIST, COLORS):
    _, metrics, ki, _ = results[K]
    kx = metrics["avg_noise"].iloc[ki]
    ky = metrics["total_demand"].iloc[ki]
    is_rec = (K == ELBOW_K)
    ax.scatter(kx, ky, marker="D", s=220 if is_rec else 100, zorder=8,
               facecolors="white", edgecolors=color,
               linewidths=3.0 if is_rec else 1.8)
    ax.scatter(kx, ky, marker="o", s=55 if is_rec else 20, zorder=9, color=color)
    ax.annotate(f"K={K}\n{ky/1000:.1f}k", xy=(kx, ky),
                xytext=(7, 7), textcoords="offset points",
                fontsize=10 if is_rec else 8.5, color=color,
                fontweight="bold" if is_rec else "normal",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=color,
                          linewidth=1.4 if is_rec else 0.7, alpha=0.92))

ax.set_xlabel("Average Noise per Site", fontsize=FS)
ax.set_ylabel("Total UAM Demand (model-predicted, unit unverified)", fontsize=FS)
ax.tick_params(labelsize=FS - 1)
ax.legend(fontsize=10, ncol=1, framealpha=0.9, title="Pareto Front", title_fontsize=10)
ax.grid(True, alpha=0.25, linewidth=0.6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT_DIR / f"exp_K_pareto_fronts{SUFFIX}.png", bbox_inches="tight")
plt.close(fig)
print(f"Saved → exp_K_pareto_fronts{SUFFIX}.png")

# ── Figure 2: HV(K) peak | demand elbow | Jaccard ─────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), dpi=150)
fig.subplots_adjust(wspace=0.42)

# Panel A — Pareto-HV vs K: plain curve, peak marked (NOT a chord/elbow plot —
# the curve is single-peaked, so the peak itself is the answer).
ax0 = axes[0]
ax0.plot(K_LIST, H_arr, 'o-', color="#4e79a7", linewidth=2.2, markersize=7, zorder=3)
ax0.scatter([HV_PEAK_K], [H_arr[hv_peak_idx]], s=280, marker="*", color=COLOR_PEAK,
            zorder=6, edgecolors="white", linewidths=0.8,
            label=f"Peak: K={HV_PEAK_K}")
ax0.set_xlabel("K (Number of Vertiports)", fontsize=FS)
ax0.set_ylabel("Pareto HV (shared ref., per-objective normalized)", fontsize=FS)
ax0.set_title(f"Pareto-HV vs K  →  peaks at K={HV_PEAK_K}", fontsize=FS, pad=6)
ax0.legend(fontsize=9, loc="upper right")
ax0.grid(True, alpha=0.25, linewidth=0.6)
ax0.spines[["top", "right"]].set_visible(False)

# Panel B — demand-only elbow (benefit side only, for comparison)
ax1 = axes[1]
ax1.plot(K_norm, D_norm, 'o-', color="#59a14f", linewidth=2.2, markersize=7, zorder=3,
         label="Demand curve (benefit only)")
ax1.plot([0, 1], [0, 1], '--', color="#888888", linewidth=1.4, label="Reference chord", zorder=2)
for i in range(1, len(K_LIST) - 1):
    xi, yi = K_norm[i], D_norm[i]
    fx = fy = (xi + yi) / 2
    is_elbow = (i == demand_elbow_idx)
    ax1.plot([xi, fx], [yi, fy], color=COLOR_REC if is_elbow else "#bbbbbb",
             linewidth=2.2 if is_elbow else 1.0, zorder=4)
    ax1.annotate(f"  K={K_LIST[i]}", (xi, yi), fontsize=8.5,
                 color=COLOR_REC if is_elbow else "#555555",
                 fontweight="bold" if is_elbow else "normal")
ax1.scatter(K_norm[demand_elbow_idx], D_norm[demand_elbow_idx], s=220, marker="*",
            color=COLOR_REC, zorder=6, edgecolors="white", linewidths=0.8)
ax1.set_xlabel("Normalized K", fontsize=FS)
ax1.set_ylabel("Normalized Total Demand", fontsize=FS)
ax1.set_title(f"Demand-only elbow (reference)  →  K={DEMAND_ELBOW_K}", fontsize=FS, pad=6)
ax1.legend(fontsize=9, loc="upper left")
ax1.grid(True, alpha=0.25, linewidth=0.6)
ax1.spines[["top", "right"]].set_visible(False)

# Panel C — Jaccard similarity heatmap
xlabels = [f"K={k}" for k in K_LIST]
im = axes[2].imshow(jac_mat, vmin=0, vmax=1, cmap="RdYlGn")
axes[2].set_xticks(range(n)); axes[2].set_xticklabels(xlabels, rotation=45, ha="right", fontsize=11)
axes[2].set_yticks(range(n)); axes[2].set_yticklabels(xlabels, fontsize=11)
rec_idx = K_LIST.index(ELBOW_K)
for spine in axes[2].spines.values():
    spine.set_visible(False)
for i in range(n):
    for j in range(n):
        txt_color = "black" if jac_mat[i, j] > 0.45 else "white"
        axes[2].text(j, i, f"{jac_mat[i, j]:.2f}", ha="center", va="center",
                     fontsize=10, color=txt_color)
for pos in [rec_idx]:
    axes[2].add_patch(plt.Rectangle((pos - 0.5, -0.5), 1, n, fill=False, ec=COLOR_REC, lw=2.5))
    axes[2].add_patch(plt.Rectangle((-0.5, pos - 0.5), n, 1, fill=False, ec=COLOR_REC, lw=2.5))
plt.colorbar(im, ax=axes[2], label="Jaccard Similarity", shrink=0.85)
axes[2].set_title("Site Overlap (Knee Point Solutions)", fontsize=FS)

fig.savefig(OUT_DIR / f"exp_K_summary{SUFFIX}.png", bbox_inches="tight")
plt.close(fig)
print(f"Saved → exp_K_summary{SUFFIX}.png")

# ── Figure 3 (main): marginal demand gain | Pareto-HV level, full K range ────
demand_all = [r["knee_total_demand"] for r in rows]
hv_all     = [r["pareto_hv_norm"]    for r in rows]
mg_d  = np.diff(np.array(demand_all, dtype=float)) / np.diff(K_arr)
ivls  = [f"$K$={K_LIST[i]}→{K_LIST[i+1]}" for i in range(len(K_LIST) - 1)]

bar_clr_d = ["#2ecc71" if K_LIST[i + 1] == DEMAND_ELBOW_K
             else COLOR_REC if K_LIST[i] >= DEMAND_ELBOW_K
             else "#aec6e8" for i in range(len(K_LIST) - 1)]
bar_clr_h = ["#2ecc71" if K_LIST[i] == HV_PEAK_K else "#aec6e8" for i in range(len(K_LIST))]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

axA = axes[0]
axA.bar(range(len(mg_d)), mg_d, color=bar_clr_d, edgecolor="white", linewidth=0.8, width=0.55)
for i, v in enumerate(mg_d):
    is_hi = bar_clr_d[i] != "#aec6e8"
    axA.text(i, v + max(mg_d) * 0.025, f"{v:.0f}", ha="center", va="bottom",
              fontsize=13, color=bar_clr_d[i] if is_hi else "#333333",
              fontweight="bold" if is_hi else "normal")
axA.set_xticks(range(len(mg_d))); axA.set_xticklabels(ivls, fontsize=12, rotation=20)
axA.set_xlabel("$K$ Interval", fontsize=14)
axA.set_ylabel("Marginal Demand Gain per Site (unit unverified)", fontsize=13)
axA.set_title(f"Benefit side (demand-only elbow: K={DEMAND_ELBOW_K})", fontsize=13)
axA.set_ylim(0, max(mg_d) * 1.25)
axA.grid(True, axis="y", alpha=0.25, linewidth=0.6)
axA.spines[["top", "right"]].set_visible(False)

axB = axes[1]
axB.bar(range(len(hv_all)), hv_all, color=bar_clr_h, edgecolor="white", linewidth=0.8, width=0.55)
for i, v in enumerate(hv_all):
    is_hi = bar_clr_h[i] != "#aec6e8"
    axB.text(i, v + max(hv_all) * 0.025, f"{v:.3f}", ha="center", va="bottom",
              fontsize=12, color=COLOR_PEAK if is_hi else "#333333",
              fontweight="bold" if is_hi else "normal")
axB.set_xticks(range(len(hv_all))); axB.set_xticklabels([f"K={k}" for k in K_LIST], fontsize=12)
axB.set_xlabel("K", fontsize=14)
axB.set_ylabel("Pareto HV (shared ref., normalized)", fontsize=13)
axB.set_title(f"Overall objective quality (peaks at K={HV_PEAK_K}, then declines)", fontsize=13)
axB.set_ylim(0, max(hv_all) * 1.25)
axB.grid(True, axis="y", alpha=0.25, linewidth=0.6)
axB.spines[["top", "right"]].set_visible(False)

fig.suptitle(f"Demand-only elbow says K={DEMAND_ELBOW_K}; correctly-normalized Pareto-HV "
             f"peaks at K={HV_PEAK_K} — the two signals disagree",
             fontsize=12.5, y=1.03)
fig.tight_layout()
for ext in ["png", "svg"]:
    fig.savefig(OUT_DIR / f"exp_K_sensitivity_main{SUFFIX}.{ext}", bbox_inches="tight")
plt.close(fig)
print(f"Saved → exp_K_sensitivity_main{SUFFIX}.png / .svg")
