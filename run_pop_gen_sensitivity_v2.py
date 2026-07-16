"""
pop_size / n_gen sensitivity, v2 — redo of exp3a/exp3b/exp3_pop_gen_sensitivity_hv
with two fixes:

1. HV comparability: the original `plot_pop_gen_sensitivity_hv.py` used
   per-config reference points and un-normalized objectives (same flaw found
   and fixed in the K sensitivity analysis) — price (~1e6) dominates a raw
   hypervolume over noise (~0.5-0.9), so "HV" was mostly a price signal.
   Fixed here with a shared reference point + per-objective min-max
   normalization, computed across ALL (pop_size/n_gen x seed) runs together.

2. Honest stability estimate: the original script's "pop=200 has lowest std"
   claim used a hardcoded dict copied by eye off another figure, not computed
   here. This script actually runs 5 seeds per pop_size/n_gen value and
   computes real mean/std from them.

3. No selective axis zooming: both demand panels use the same y-from-0
   convention, so no configuration is made to visually look better/worse by
   choice of axis range.

Fixed K=30 throughout (matches the original exp3 setup). Outputs use a
"_v2" suffix and do not overwrite the original exp3a/exp3b/exp3_pop_gen_* files.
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

BASE    = Path("/home/b5by/zhirong.b5by/work/willey revise")
OUT_DIR = BASE / "sensitivity_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUFFIX  = "_v2"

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

price = cand_rows["Avg_House_Price"].astype(float); price = price.fillna(price.median())
dist  = cand_rows["Dist_km"].astype(float);          dist  = dist.fillna(dist.median())
noise = cand_rows["noise"].astype(float);             noise = noise.fillna(noise.mean())

D = cand_rows["d_mean"].to_numpy()
C = noise.to_numpy()
P = price.to_numpy()
Kd = dist.to_numpy()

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

def run_nsga2(d, c, p, k, K, pop_size, n_gen, seed):
    problem = LocationProblem(d, c, p, k)
    algo    = NSGA2(pop_size=pop_size, repair=FixedKRepair(K, importance=d))
    res     = minimize(problem, algo, get_termination("n_gen", n_gen),
                        seed=seed, verbose=False, save_history=False)
    X_last = res.pop.get("X")
    Xbin   = FixedKRepair(K, d)._do(problem, (X_last >= 0.5).astype(int))
    total_d = (Xbin * d).sum(axis=1); avg_c = (Xbin * c).sum(axis=1) / K
    total_p = (Xbin * p).sum(axis=1); total_k = (Xbin * k).sum(axis=1)
    pts    = np.column_stack([avg_c, -total_d])
    nd_idx = NonDominatedSorting().do(pts, only_non_dominated_front=True)
    metrics = pd.DataFrame({"total_demand": total_d[nd_idx], "avg_noise": avg_c[nd_idx],
                             "total_price": total_p[nd_idx], "total_dist": total_k[nd_idx]}).reset_index(drop=True)
    mn, mx = avg_c.min(), avg_c.max(); dn, dx = total_d.min(), total_d.max()
    n_norm = (metrics["avg_noise"] - mn) / max(mx - mn, 1e-12)
    d_norm = (dx - metrics["total_demand"]) / max(dx - dn, 1e-12)
    knee_idx = int(np.argmin(np.sqrt(n_norm**2 + d_norm**2)))
    F4 = np.column_stack([-total_d[nd_idx], avg_c[nd_idx], total_p[nd_idx], total_k[nd_idx]])
    return metrics, knee_idx, F4

K_FIXED  = 30
POP_LIST = [50, 80, 120, 160, 200, 320]
GEN_LIST = [50, 100, 150, 200, 300, 400]
SEEDS    = [0, 1, 2, 3, 4]

print(f"=== pop_size sweep (K={K_FIXED}, n_gen=200, {len(SEEDS)} seeds each) ===")
pop_runs = {}   # (pop, seed) -> (metrics, ki, F4)
for pop in POP_LIST:
    for sd in SEEDS:
        metrics, ki, F4 = run_nsga2(D, C, P, Kd, K=K_FIXED, pop_size=pop, n_gen=200, seed=sd)
        pop_runs[(pop, sd)] = (metrics, ki, F4)
    print(f"  pop={pop:3d} done")

print(f"\n=== n_gen sweep (K={K_FIXED}, pop_size=160, {len(SEEDS)} seeds each) ===")
gen_runs = {}
for gen in GEN_LIST:
    for sd in SEEDS:
        metrics, ki, F4 = run_nsga2(D, C, P, Kd, K=K_FIXED, pop_size=160, n_gen=gen, seed=sd)
        gen_runs[(gen, sd)] = (metrics, ki, F4)
    print(f"  gen={gen:3d} done")

# ── shared reference + normalization across EVERY run in both sweeps ─────────
all_F4 = np.vstack([v[2] for v in pop_runs.values()] + [v[2] for v in gen_runs.values()])
OBJ_MIN = all_F4.min(axis=0)
OBJ_MAX = all_F4.max(axis=0)
OBJ_RNG = np.maximum(OBJ_MAX - OBJ_MIN, 1e-12)
NORM_REF = np.ones(4) * 1.05
print(f"\nShared normalization range (min..max): {list(zip(np.round(OBJ_MIN,2), np.round(OBJ_MAX,2)))}")

def hv_of(F4):
    F4n = (F4 - OBJ_MIN) / OBJ_RNG
    return float(HV(ref_point=NORM_REF).do(F4n))

def aggregate(param_list, runs, key_name):
    rows = []
    for val in param_list:
        demands, noises, hvs = [], [], []
        for sd in SEEDS:
            metrics, ki, F4 = runs[(val, sd)]
            demands.append(metrics["total_demand"].iloc[ki])
            noises.append(metrics["avg_noise"].iloc[ki])
            hvs.append(hv_of(F4))
        rows.append({
            key_name: val,
            "demand_mean": np.mean(demands), "demand_std": np.std(demands),
            "noise_mean":  np.mean(noises),  "noise_std":  np.std(noises),
            "hv_mean":     np.mean(hvs),     "hv_std":     np.std(hvs),
        })
    return pd.DataFrame(rows)

df_pop = aggregate(POP_LIST, pop_runs, "pop_size")
df_gen = aggregate(GEN_LIST, gen_runs, "n_gen")
df_pop.to_csv(OUT_DIR / f"exp3a_pop_summary{SUFFIX}.csv", index=False)
df_gen.to_csv(OUT_DIR / f"exp3b_gen_summary{SUFFIX}.csv", index=False)
print("\n-- pop_size (mean ± std across 5 seeds) --")
print(df_pop.to_string(index=False))
print("\n-- n_gen (mean ± std across 5 seeds) --")
print(df_gen.to_string(index=False))

best_pop_by_std = int(df_pop.loc[df_pop["demand_std"].idxmin(), "pop_size"])
best_pop_by_hv  = int(df_pop.loc[df_pop["hv_mean"].idxmax(), "pop_size"])
best_gen_by_std = int(df_gen.loc[df_gen["demand_std"].idxmin(), "n_gen"])
best_gen_by_hv  = int(df_gen.loc[df_gen["hv_mean"].idxmax(), "n_gen"])
print(f"\nLowest demand-std pop_size = {best_pop_by_std} | Highest HV pop_size = {best_pop_by_hv}")
print(f"Lowest demand-std n_gen    = {best_gen_by_std} | Highest HV n_gen    = {best_gen_by_hv}")

# ── honest plot: same axis convention (start at 0) for every panel ───────────
fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=150)
fig.subplots_adjust(hspace=0.4, wspace=0.32)
COLOR_HI, COLOR_LO = "#c0392b", "#aec6e8"

def bar_with_err(ax, x_labels, means, stds, best_idx, ylabel, title):
    colors = [COLOR_HI if i == best_idx else COLOR_LO for i in range(len(means))]
    ax.bar(range(len(means)), means, yerr=stds, color=colors, edgecolor="white",
           linewidth=0.6, capsize=4, width=0.55)
    ax.set_ylim(0, max(np.array(means) + np.array(stds)) * 1.2)
    ax.set_xticks(range(len(x_labels))); ax.set_xticklabels(x_labels)
    ax.set_ylabel(ylabel, fontsize=9); ax.set_title(title, fontsize=10)
    ax.grid(True, axis="y", alpha=0.3, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)

bar_with_err(axes[0,0], [str(p) for p in POP_LIST], df_pop["demand_mean"], df_pop["demand_std"],
             POP_LIST.index(best_pop_by_std),
             "Mean Total Demand (± std, 5 seeds)", "(a) Demand vs pop_size (y from 0, no zoom)")
axes[0,0].set_xlabel("Population Size", fontsize=10)

bar_with_err(axes[0,1], [str(g) for g in GEN_LIST], df_gen["demand_mean"], df_gen["demand_std"],
             GEN_LIST.index(best_gen_by_std),
             "Mean Total Demand (± std, 5 seeds)", "(b) Demand vs n_gen (y from 0, no zoom)")
axes[0,1].set_xlabel("Number of Generations", fontsize=10)

bar_with_err(axes[1,0], [str(p) for p in POP_LIST], df_pop["hv_mean"], df_pop["hv_std"],
             POP_LIST.index(best_pop_by_hv),
             "Pareto HV (shared ref., normalized)", "(c) HV vs pop_size")
axes[1,0].set_xlabel("Population Size", fontsize=10)

bar_with_err(axes[1,1], [str(g) for g in GEN_LIST], df_gen["hv_mean"], df_gen["hv_std"],
             GEN_LIST.index(best_gen_by_hv),
             "Pareto HV (shared ref., normalized)", "(d) HV vs n_gen")
axes[1,1].set_xlabel("Number of Generations", fontsize=10)

fig.suptitle("pop_size / n_gen sensitivity at K=30 (5 seeds, error bars = real std, "
             "HV = shared-reference + per-objective-normalized)", fontsize=12, y=1.02)
for ext in ["png", "svg"]:
    fig.savefig(OUT_DIR / f"exp3_pop_gen_sensitivity{SUFFIX}.{ext}", bbox_inches="tight")
plt.close(fig)
print(f"\nSaved → exp3_pop_gen_sensitivity{SUFFIX}.png / .svg")
