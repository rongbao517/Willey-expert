"""
Joint pop_size x n_gen sensitivity, v2.

The earlier sweep (run_pop_gen_sensitivity_v2.py) varied pop_size and n_gen
one at a time (fixing the other at a default) — a one-factor-at-a-time (OFAT)
design. OFAT cannot detect interaction effects: the best n_gen found while
pop_size was held at 160 is not guaranteed to still be best once pop_size is
changed, and vice versa. This script instead runs the full Cartesian grid of
POP_LIST x GEN_LIST (36 combinations), each with multiple seeds, and reports
the JOINT optimum plus a heatmap so any interaction is visible directly.

Fixed K=30 throughout (matches the OFAT setup). HV uses the same fix as
everywhere else in this project: a single reference point shared across ALL
runs in this sweep, computed on per-objective min-max normalized objectives.

Outputs use a "_joint" suffix; nothing else on disk is touched.
"""
import ast
import time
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
SUFFIX  = "_joint"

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
POP_LIST = [50, 80, 120, 160, 200, 320, 500, 640]
GEN_LIST = [50, 100, 150, 200, 300, 400]
SEEDS    = [0, 1, 2]

t0 = time.time()
print(f"=== joint grid: {len(POP_LIST)} pop x {len(GEN_LIST)} gen x {len(SEEDS)} seeds "
      f"= {len(POP_LIST)*len(GEN_LIST)*len(SEEDS)} runs (K={K_FIXED}) ===")
runs = {}   # (pop, gen, seed) -> (metrics, ki, F4)
for pop in POP_LIST:
    for gen in GEN_LIST:
        for sd in SEEDS:
            metrics, ki, F4 = run_nsga2(D, C, P, Kd, K=K_FIXED, pop_size=pop, n_gen=gen, seed=sd)
            runs[(pop, gen, sd)] = (metrics, ki, F4)
    print(f"  pop={pop:3d} row done  ({time.time()-t0:.0f}s elapsed)")

# ── shared reference + normalization across the ENTIRE grid ──────────────────
all_F4 = np.vstack([v[2] for v in runs.values()])
OBJ_MIN = all_F4.min(axis=0)
OBJ_MAX = all_F4.max(axis=0)
OBJ_RNG = np.maximum(OBJ_MAX - OBJ_MIN, 1e-12)
NORM_REF = np.ones(4) * 1.05

def hv_of(F4):
    F4n = (F4 - OBJ_MIN) / OBJ_RNG
    return float(HV(ref_point=NORM_REF).do(F4n))

rows = []
for pop in POP_LIST:
    for gen in GEN_LIST:
        demands, hvs = [], []
        for sd in SEEDS:
            metrics, ki, F4 = runs[(pop, gen, sd)]
            demands.append(metrics["total_demand"].iloc[ki])
            hvs.append(hv_of(F4))
        rows.append({
            "pop_size": pop, "n_gen": gen,
            "demand_mean": np.mean(demands), "demand_std": np.std(demands),
            "hv_mean": np.mean(hvs), "hv_std": np.std(hvs),
        })

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / f"exp3_pop_gen{SUFFIX}_summary.csv", index=False)
print(f"\nSaved CSV → exp3_pop_gen{SUFFIX}_summary.csv  (total time {time.time()-t0:.0f}s)")

# ── joint optimum ─────────────────────────────────────────────────────────────
best_row = df.loc[df["hv_mean"].idxmax()]
print(f"\nJoint HV optimum: pop_size={int(best_row['pop_size'])}, n_gen={int(best_row['n_gen'])}, "
      f"HV={best_row['hv_mean']:.4f}")

# per-pop_size best n_gen (and vice versa) — reveals interaction if these
# "best n_gen given pop_size" values are not all the same
best_gen_per_pop = df.loc[df.groupby("pop_size")["hv_mean"].idxmax()][["pop_size", "n_gen", "hv_mean"]]
best_pop_per_gen = df.loc[df.groupby("n_gen")["hv_mean"].idxmax()][["n_gen", "pop_size", "hv_mean"]]
print("\nBest n_gen for each pop_size (interaction check — should all match if no interaction):")
print(best_gen_per_pop.to_string(index=False))
print("\nBest pop_size for each n_gen (interaction check):")
print(best_pop_per_gen.to_string(index=False))

# ── heatmap ────────────────────────────────────────────────────────────────────
pivot = df.pivot(index="pop_size", columns="n_gen", values="hv_mean")
pivot = pivot.loc[POP_LIST, GEN_LIST]

fig, ax = plt.subplots(figsize=(8, 8.5), dpi=150)
im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(GEN_LIST))); ax.set_xticklabels(GEN_LIST, fontsize=12)
ax.set_yticks(range(len(POP_LIST))); ax.set_yticklabels(POP_LIST, fontsize=12)
ax.set_xlabel("n_gen", fontsize=13)
ax.set_ylabel("pop_size", fontsize=13)
for i in range(len(POP_LIST)):
    for j in range(len(GEN_LIST)):
        val = pivot.values[i, j]
        is_best = (POP_LIST[i] == best_row["pop_size"] and GEN_LIST[j] == best_row["n_gen"])
        ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                fontsize=11, color="white" if val < pivot.values.max()*0.6 else "black",
                fontweight="bold" if is_best else "normal")
        if is_best:
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=False, ec="red", lw=2.5))
plt.colorbar(im, ax=ax, label="Pareto HV (shared ref., normalized, mean of 3 seeds)")
fig.tight_layout()
fig.savefig(OUT_DIR / f"exp3_pop_gen{SUFFIX}_heatmap.png", bbox_inches="tight")
plt.close(fig)
print(f"Saved → exp3_pop_gen{SUFFIX}_heatmap.png")
