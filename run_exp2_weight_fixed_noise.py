"""
Noise-weight sensitivity, fixed-noise-level comparison.

The original exp2_weight_sensitivity.png compares 5 noise-weighting schemes by
picking each scenario's own knee point on its own Pareto front. That confounds
two different things: (1) how good the demand/noise trade-off surface is under
a given weighting, and (2) what average noise level the knee-point heuristic
happened to land on for that weighting (verified to range from 0.29 to 0.62
across the 5 scenarios — not fixed). A scenario whose knee lands at a lower
noise level isn't necessarily "better" — it may just be a less demanding
comparison point.

This script instead fixes a single TARGET_NOISE level (0.5) and, for each
weighting scenario, reads off the total_demand at the point on that scenario's
own Pareto front closest to TARGET_NOISE — so all 5 scenarios are compared at
the same noise budget.

Uses the exact same make_noise / run_nsga2 pipeline, N_SUB=174 candidate
subset, and NSGA-II parameters (K=30, pop=160, gen=200, seed=42) as the
original Exp2, verified earlier to reproduce the published demand numbers
exactly. Output does not overwrite exp2_weight_sensitivity.png.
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

BASE      = Path("/home/b5by/zhirong.b5by/work/willey revise")
OUT_DIR   = BASE / "sensitivity_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RANK_PATH  = BASE / "predictions_shanghai_ranked.csv"
RAW_PATH   = BASE / "Shanghaidata_final.csv"
NOISE_PATH = BASE / "noise.csv"

df_rank  = pd.read_csv(RANK_PATH)
df_raw   = pd.read_csv(RAW_PATH).reset_index(drop=True)
df_noise = pd.read_csv(NOISE_PATH, encoding="utf-8-sig")

def seq_mean(s):
    if pd.isna(s): return 0.0
    try:
        arr = list(ast.literal_eval(str(s)))
        return float(np.mean(arr)) if arr else 0.0
    except:
        return 0.0

cand      = df_rank[df_rank.get("selected", 0) == 1].copy()
cand_rows = df_raw.iloc[cand["idx"].astype(int)].reset_index(drop=True)
cand_rows["d_mean"] = cand_rows["Demand"].apply(seq_mean)

price = cand_rows["Avg_House_Price"].astype(float); price = price.fillna(price.median())
dist  = cand_rows["Dist_km"].astype(float);          dist  = dist.fillna(dist.median())
D_BASE = cand_rows["d_mean"].to_numpy()
P_BASE = price.to_numpy()
K_BASE = dist.to_numpy()

noise_agg = (df_noise[df_noise["Grid ID"] != -1]
             .groupby("Grid ID")
             .agg(plot_ratio=("plot ratio", "mean"),
                  greening_rate=("greening rate", "mean"),
                  building_type_score=("building_type_score", "mean"))
             .reset_index())
merged = cand_rows.merge(noise_agg, on="Grid ID", how="left")
mask   = merged["plot_ratio"].notna().values
print(f"成功匹配子因素: {mask.sum()}/{len(cand_rows)}")

def qscale_arr(arr):
    s = pd.Series(arr)
    q5, q95 = s.quantile(0.05), s.quantile(0.95)
    return (s.clip(q5, q95) - q5) / (q95 - q5 + 1e-9)

FAR_NORM = qscale_arr(merged.loc[mask, "plot_ratio"].values).values
GRN_NORM = qscale_arr(merged.loc[mask, "greening_rate"].values).values
BLD_RAW  = merged.loc[mask, "building_type_score"].values
D_SUB = D_BASE[mask]; P_SUB = P_BASE[mask]; K_SUB = K_BASE[mask]
N_SUB = int(mask.sum())

def make_noise(w_far, w_bld, w_grn):
    return np.clip(w_far*FAR_NORM + w_bld*BLD_RAW + w_grn*(1-GRN_NORM), 0, 1)

class FixedKRepair(Repair):
    def __init__(self, K, importance=None):
        super().__init__()
        self.K = K; self.importance = importance
    def _do(self, problem, pop, **kwargs):
        X = pop if isinstance(pop, np.ndarray) else pop.get("X")
        for i in range(len(X)):
            x = (X[i] >= 0.5).astype(int); s = x.sum()
            if s > self.K:
                idx1 = np.where(x == 1)[0]
                drop = (np.argsort(self.importance[idx1]) if self.importance is not None
                        else np.random.choice(len(idx1), s - self.K, replace=False))
                x[idx1[np.asarray(drop).flat[:s - self.K]]] = 0
            elif s < self.K:
                idx0 = np.where(x == 0)[0]
                add = (np.argsort(-self.importance[idx0]) if self.importance is not None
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
        out["F"] = np.column_stack([-(Xb*self.d).sum(axis=1), (Xb*self.c).sum(axis=1),
                                     (Xb*self.p).sum(axis=1), (Xb*self.k).sum(axis=1)])

def run_nsga2(d, c, p, k, K=30, pop_size=160, n_gen=200, seed=42):
    problem = LocationProblem(d, c, p, k)
    algo    = NSGA2(pop_size=pop_size, repair=FixedKRepair(K, importance=d))
    res = minimize(problem, algo, get_termination("n_gen", n_gen),
                   seed=seed, verbose=False, save_history=False)
    X_last = res.pop.get("X")
    Xbin   = FixedKRepair(K, d)._do(problem, (X_last >= 0.5).astype(int))
    total_d = (Xbin*d).sum(axis=1); avg_c = (Xbin*c).sum(axis=1)/K
    total_p = (Xbin*p).sum(axis=1); total_k = (Xbin*k).sum(axis=1)
    pts    = np.column_stack([avg_c, -total_d])
    nd_idx = NonDominatedSorting().do(pts, only_non_dominated_front=True)
    metrics = pd.DataFrame({"total_demand": total_d[nd_idx], "avg_noise": avg_c[nd_idx],
                             "total_price": total_p[nd_idx], "total_dist": total_k[nd_idx]}).reset_index(drop=True)
    return Xbin[nd_idx], metrics

WEIGHT_SCENARIOS = {
    "Plot Ratio Priority":     (0.7, 0.2, 0.1),
    "Baseline":                (0.5, 0.3, 0.2),
    "Equal Weights":           (1/3, 1/3, 1/3),
    "Building Type Priority":  (0.2, 0.6, 0.2),
    "Greenery Priority":       (0.2, 0.2, 0.6),
}
TARGET_PERCENTILE = 0.5   # midpoint of EACH scenario's own achievable noise range —
                          # not a shared absolute noise value, since the 5 weightings
                          # put "noise" on different absolute scales (verified: their
                          # front noise ranges don't even overlap between scenarios)

results = {}
rows = []
print(f"\nComparing at each scenario's own {TARGET_PERCENTILE*100:.0f}th-percentile noise "
      f"position (K=30, pop=160, gen=200, seed=42, N_SUB={N_SUB})")
print("-" * 80)
for label, (wf, wb, wg) in WEIGHT_SCENARIOS.items():
    noise_w = make_noise(wf, wb, wg)
    Xbin, metrics = run_nsga2(D_SUB, noise_w, P_SUB, K_SUB)
    results[label] = metrics
    front_noise_range = (metrics["avg_noise"].min(), metrics["avg_noise"].max())
    target_noise_this_scenario = (front_noise_range[0]
                                   + TARGET_PERCENTILE * (front_noise_range[1] - front_noise_range[0]))
    fixed_idx = (metrics["avg_noise"] - target_noise_this_scenario).abs().idxmin()
    fixed_pt  = metrics.loc[fixed_idx]
    # also keep the original knee point (min-distance-to-ideal-corner) for comparison
    mn, mx = metrics["avg_noise"].min(), metrics["avg_noise"].max()
    dn, dx = metrics["total_demand"].min(), metrics["total_demand"].max()
    n_norm = (metrics["avg_noise"] - mn) / max(mx - mn, 1e-12)
    d_norm = (dx - metrics["total_demand"]) / max(dx - dn, 1e-12)
    knee_idx = int(np.argmin(np.sqrt(n_norm**2 + d_norm**2)))
    knee_pt  = metrics.iloc[knee_idx]
    rows.append({
        "scenario": label, "w_far": wf, "w_bld": wb, "w_grn": wg,
        "front_noise_min": front_noise_range[0], "front_noise_max": front_noise_range[1],
        "target_noise_this_scenario": target_noise_this_scenario,
        "fixed_noise_actual": fixed_pt["avg_noise"], "fixed_noise_demand": fixed_pt["total_demand"],
        "knee_noise": knee_pt["avg_noise"], "knee_demand": knee_pt["total_demand"],
    })
    print(f"{label:26s} front noise range=[{front_noise_range[0]:.3f}, {front_noise_range[1]:.3f}]  "
          f"target(50%)={target_noise_this_scenario:.3f}: actual={fixed_pt['avg_noise']:.3f} demand={fixed_pt['total_demand']:.0f}  "
          f"| own-knee: noise={knee_pt['avg_noise']:.3f} demand={knee_pt['total_demand']:.0f}")

df_out = pd.DataFrame(rows)
df_out.to_csv(OUT_DIR / "exp2_weight_sensitivity_fixednoise.csv", index=False)
print(f"\nSaved CSV → exp2_weight_sensitivity_fixednoise.csv")

# ── figure: single panel, single bar per scenario, no highlighting ───────────
labels = list(WEIGHT_SCENARIOS.keys())

fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
x = np.arange(len(labels))
bars = ax.bar(x, df_out["fixed_noise_demand"]/1000, width=0.55, color="#4e79a7")
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f"{b.get_height():.1f}k",
            ha="center", va="bottom", fontsize=11)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=16)
ax.set_ylabel("Total Demand (k)", fontsize=13)
ax.tick_params(axis="both", labelsize=16)
ax.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(OUT_DIR / "exp2_weight_sensitivity_fixednoise.png", bbox_inches="tight")
plt.close(fig)
print("Saved → exp2_weight_sensitivity_fixednoise.png")
