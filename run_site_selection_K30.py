# -*- coding: utf-8 -*-
# ==========================================================
# Stage-2 NSGA-II (fixed K=30) + Pareto(K=30) plot with knee
# Local re-run of Updated_NAS.ipynb cell 23/26, which crashed
# before writing selected_sites_K30.csv (pandas.join column
# overlap on d_mean/c_mean — predictions_shanghai_ranked.csv
# already carries those columns from the ranking step).
# ==========================================================
import os, ast
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.core.repair import Repair

BASE_DIR  = Path(__file__).parent
rank_path = BASE_DIR / "predictions_shanghai_ranked.csv"
raw_path  = BASE_DIR / "Shanghaidata_final.csv"

df_rank = pd.read_csv(rank_path)
df_raw  = pd.read_csv(raw_path)

cand = df_rank[df_rank.get("selected", 0) == 1].copy()
assert not cand.empty, "predictions_shanghai_ranked.csv 中没有 selected==1 的候选点。"
df_raw_reset = df_raw.reset_index(drop=True)
cand_rows = df_raw_reset.iloc[cand["idx"].astype(int)].copy()

def seq_mean(s):
    if pd.isna(s):
        return 0.0
    try:
        arr = list(ast.literal_eval(str(s)))
        return float(np.mean(arr)) if len(arr) else 0.0
    except Exception:
        return 0.0

# cand already carries d_mean/c_mean from the upstream ranking step;
# only price/distance need to be pulled from the raw Shanghai table.
price = cand_rows["Avg_House_Price"].astype(float)
dist  = cand_rows["Dist_km"].astype(float)
price = price.fillna(price.median())
dist  = dist.fillna(dist.median())

d_values = cand["d_mean"].to_numpy()
c_values = cand["c_mean"].to_numpy()
p_values = price.to_numpy()
k_values = dist.to_numpy()

n_var = len(cand)
print("候选点数量:", n_var)

class FixBinaryAndCardinality(Repair):
    def __init__(self, N, importance=None):
        super().__init__()
        self.N = N
        self.importance = importance

    def _do(self, problem, pop, **kwargs):
        X = pop if isinstance(pop, np.ndarray) else pop.get("X")
        for i in range(len(X)):
            x = (X[i] >= 0.5).astype(int)
            s = x.sum()
            if s > self.N:
                idx1 = np.where(x == 1)[0]
                if self.importance is not None:
                    drop = np.argsort(self.importance[idx1])[: (s - self.N)]
                else:
                    drop = np.random.choice(len(idx1), s - self.N, replace=False)
                x[idx1[drop]] = 0
            elif s < self.N:
                idx0 = np.where(x == 0)[0]
                if self.importance is not None:
                    add = np.argsort(-self.importance[idx0])[: (self.N - s)]
                else:
                    add = np.random.choice(len(idx0), self.N - s, replace=False)
                x[idx0[add]] = 1
            X[i] = x
        return X

SELECT_N = 30

class LocationSelection(Problem):
    def __init__(self, d, c, p, k):
        super().__init__(n_var=len(d), n_obj=4, xl=0, xu=1, type_var=float)
        self.d = d; self.c = c; self.p = p; self.k = k

    def _evaluate(self, X, out, *args, **kwargs):
        Xb = (X >= 0.5).astype(int)
        total_d = (Xb * self.d).sum(axis=1)
        total_c = (Xb * self.c).sum(axis=1)
        total_p = (Xb * self.p).sum(axis=1)
        total_k = (Xb * self.k).sum(axis=1)
        out["F"] = np.column_stack([-total_d, total_c, total_p, total_k])

problem = LocationSelection(d_values, c_values, p_values, k_values)

algorithm   = NSGA2(pop_size=160, repair=FixBinaryAndCardinality(SELECT_N, importance=d_values))
termination = get_termination("n_gen", 200)

res = minimize(problem, algorithm, termination, seed=42, verbose=True, save_history=True)

def binarize_repair(X):
    Xb = (X >= 0.5).astype(int)
    rep = FixBinaryAndCardinality(SELECT_N, importance=d_values)
    return rep._do(problem, Xb)

def eval_metrics(Xbin):
    total_d = (Xbin * d_values).sum(axis=1)
    avg_c   = (Xbin * c_values).sum(axis=1) / SELECT_N
    return avg_c, total_d

Xs = [h.pop.get("X") for h in res.history[-20:]]
X_all = np.vstack(Xs)
X_all = binarize_repair(X_all)
noise_all, demand_all = eval_metrics(X_all)

X_last = binarize_repair(res.pop.get("X"))
noise_last, demand_last = eval_metrics(X_last)

pts = np.column_stack([noise_last, demand_last])
dom = np.zeros(len(pts), dtype=bool)
for i, (nx, dy) in enumerate(pts):
    if np.any((pts[:, 0] <= nx) & (pts[:, 1] >= dy) & ((pts[:, 0] < nx) | (pts[:, 1] > dy))):
        dom[i] = True
front_mask = ~dom
front_noise = noise_last[front_mask]
front_demand = demand_last[front_mask]

mn, mx = noise_all.min(), noise_all.max()
dn, dx = demand_all.min(), demand_all.max()
n_norm = (front_noise - mn) / max(mx - mn, 1e-12)
d_norm = (dx - front_demand) / max(dx - dn, 1e-12)
knee_i = np.argmin(np.sqrt(n_norm ** 2 + d_norm ** 2))
knee_noise = front_noise[knee_i]
knee_demand = front_demand[knee_i]

def random_cloud(n_samples=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(n_var)
    noises, demands = [], []
    for _ in range(n_samples):
        chosen = rng.choice(idx, size=SELECT_N, replace=False)
        x = np.zeros(n_var, dtype=int); x[chosen] = 1
        n, d = eval_metrics(x.reshape(1, -1))
        noises.append(n[0]); demands.append(d[0])
    return np.array(noises), np.array(demands)

bg_noise, bg_demand = random_cloud(300, seed=0)

fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=150)
ax.scatter(bg_noise, bg_demand, s=10, alpha=0.15, label="random combos (K=30)")
ax.scatter(noise_all, demand_all, s=14, alpha=0.35, label="NSGA-II solutions (K=30)")
ax.plot(np.sort(front_noise), front_demand[np.argsort(front_noise)], lw=2, label="Pareto front")
ax.scatter([knee_noise], [knee_demand], marker="*", s=220, label="selected knee")
ax.set_xlabel("Average Noise (lower is better)")
ax.set_ylabel("Total Demand (higher is better)")
sf = ScalarFormatter(useMathText=True)
sf.set_scientific(True)
sf.set_powerlimits((0, 0))
sf.set_useOffset(False)
ax.yaxis.set_major_formatter(sf)
ax.legend(loc="best", frameon=True)
plt.tight_layout()

fig_path_png = BASE_DIR / "pareto_K30.png"
fig_path_pdf = BASE_DIR / "pareto_K30.pdf"
plt.savefig(fig_path_png, bbox_inches="tight")
plt.savefig(fig_path_pdf, bbox_inches="tight")
print("保存图：", fig_path_png, "和", fig_path_pdf)

out_csv = BASE_DIR / "stage2_population_K30.csv"
pd.DataFrame({"avg_noise": noise_all, "total_demand": demand_all}).to_csv(out_csv, index=False)
print("已导出组合级数据：", out_csv)

best_mask = (noise_last == knee_noise) & (demand_last == knee_demand)
if not np.any(best_mask):
    idx_best = int(np.argmin((noise_last - knee_noise) ** 2 + (demand_last - knee_demand) ** 2))
else:
    idx_best = int(np.where(best_mask)[0][0])

X_best = X_last[idx_best]
chosen_idx_in_cand = np.where(X_best == 1)[0]
sites_csv = BASE_DIR / "selected_sites_K30.csv"

final_points = cand.iloc[chosen_idx_in_cand].reset_index(drop=True)
final_attach = cand_rows.iloc[chosen_idx_in_cand][["Avg_House_Price", "Dist_km"]].reset_index(drop=True)
final_points = final_points.join(final_attach)
final_points.to_csv(sites_csv, index=False)
print("膝点解所选 30 个站点已导出：", sites_csv)
