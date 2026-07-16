# -*- coding: utf-8 -*-
# ==========================================================
# Stage-2 NSGA-II (fixed K=30), v3: same as run_site_selection_K30_v2.py,
# but the 187 candidates (predictions_shanghai_ranked.csv, selected==1) are
# first intersected with the rule-based pre-filter from filter_candidates.py:
#   Rule 1 - Tourist attraction:     Area Type == 1.0
#   Rule 2 - Sports / recreation:    Area Type == 5.0
#   Rule 3 - High noise environment: noise > 0.80
#   Rule 4 - Extremely low demand:   Total_demand < 1303
# 5 of the 187 candidates fall under these rules (1 tourist, 4 hi_noise) and
# are dropped, leaving 182 candidates for the NSGA-II optimization.
# Everything else (objectives, NSGA-II settings, knee-point selection) is
# unchanged from run_site_selection_K30_v2.py.
# ==========================================================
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

BASE_DIR = Path(__file__).parent
real_demand_path = BASE_DIR / "candidate_real_demand.csv"
raw_path = BASE_DIR / "Shanghaidata_final.csv"

cand_all = pd.read_csv(real_demand_path)
df_raw = pd.read_csv(raw_path, encoding="utf-8-sig").reset_index(drop=True)
cand_rows_all = df_raw.iloc[cand_all["idx"].astype(int)].copy().reset_index(drop=True)

# ── apply the same 4 pre-filter rules from filter_candidates.py ──────────────
TOURIST_TYPE     = 1.0
SPORTS_TYPE      = 5.0
NOISE_THRESHOLD  = 0.80
DEMAND_THRESHOLD = 1303.0

atype = cand_rows_all["Area Type"].astype(float)
noise = cand_rows_all["noise"].astype(float)
td    = cand_rows_all["Total_demand"].astype(float)

excluded_mask = (
    (atype == TOURIST_TYPE) |
    (atype == SPORTS_TYPE) |
    (noise > NOISE_THRESHOLD) |
    (td < DEMAND_THRESHOLD)
)
print(f"Candidates before filter: {len(cand_all)}")
print(f"Excluded by rule filter:  {int(excluded_mask.sum())}")
keep_mask = ~excluded_mask.to_numpy()

cand      = cand_all.loc[keep_mask].reset_index(drop=True)
cand_rows = cand_rows_all.loc[keep_mask].reset_index(drop=True)
print(f"Candidates after filter:  {len(cand)}")

price = cand_rows["Avg_House_Price"].astype(float)
dist = cand_rows["Dist_km"].astype(float)
price = price.fillna(price.median())
dist = dist.fillna(dist.median())

d_values = cand["real_total_demand"].to_numpy().astype(float)
c_values = cand["c_mean"].to_numpy()
p_values = price.to_numpy()
k_values = dist.to_numpy()

n_var = len(cand)
print("候选点数量:", n_var)
print(f"real demand range: [{d_values.min():.0f}, {d_values.max():.0f}]")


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

algorithm = NSGA2(pop_size=160, repair=FixBinaryAndCardinality(SELECT_N, importance=d_values))
termination = get_termination("n_gen", 200)

res = minimize(problem, algorithm, termination, seed=42, verbose=True, save_history=True)


def binarize_repair(X):
    Xb = (X >= 0.5).astype(int)
    rep = FixBinaryAndCardinality(SELECT_N, importance=d_values)
    return rep._do(problem, Xb)


def eval_metrics(Xbin):
    total_d = (Xbin * d_values).sum(axis=1)
    avg_c = (Xbin * c_values).sum(axis=1) / SELECT_N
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
ax.set_ylabel("Total Real Demand (higher is better)")
sf = ScalarFormatter(useMathText=True)
sf.set_scientific(True)
sf.set_powerlimits((0, 0))
sf.set_useOffset(False)
ax.yaxis.set_major_formatter(sf)
ax.legend(loc="best", frameon=True)
plt.tight_layout()

plt.savefig(BASE_DIR / "pareto_K30_v3_filtered.png", bbox_inches="tight")
plt.savefig(BASE_DIR / "pareto_K30_v3_filtered.pdf", bbox_inches="tight")
print("保存图：pareto_K30_v3_filtered.png/pdf")

pd.DataFrame({"avg_noise": noise_all, "total_demand": demand_all}).to_csv(
    BASE_DIR / "stage2_population_K30_v3_filtered.csv", index=False)

best_mask = (noise_last == knee_noise) & (demand_last == knee_demand)
if not np.any(best_mask):
    idx_best = int(np.argmin((noise_last - knee_noise) ** 2 + (demand_last - knee_demand) ** 2))
else:
    idx_best = int(np.where(best_mask)[0][0])

X_best = X_last[idx_best]
chosen_idx_in_cand = np.where(X_best == 1)[0]
sites_csv = BASE_DIR / "selected_sites_K30_v3_filtered.csv"

final_points = cand.iloc[chosen_idx_in_cand].reset_index(drop=True)
final_attach = cand_rows.iloc[chosen_idx_in_cand][["Avg_House_Price", "Dist_km"]].reset_index(drop=True)
final_points = final_points.join(final_attach)
final_points.to_csv(sites_csv, index=False)
print("膝点解所选 30 个站点已导出：", sites_csv)

# ── comparison vs the un-filtered v2 result ──────────────────────────────────
old_csv = BASE_DIR / "selected_sites_K30_v2.csv"
if old_csv.exists():
    old_sites = pd.read_csv(old_csv)
    old_gids = set(old_sites["Grid ID"].tolist()) if "Grid ID" in old_sites.columns else set()
    new_gids = set(final_points["Grid ID"].tolist()) if "Grid ID" in final_points.columns else set()
    if old_gids and new_gids:
        print(f"\nOverlap with old (unfiltered) K30_v2 selection: {len(old_gids & new_gids)}/30")
        print(f"Sites dropped from old selection:  {sorted(old_gids - new_gids)}")
        print(f"New sites not in old selection:     {sorted(new_gids - old_gids)}")
