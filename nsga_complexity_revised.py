import os
import time
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.optimize import minimize
from pymoo.termination import get_termination

OUT_DIR = Path('nsga_complexity')
OUT_DIR.mkdir(exist_ok=True)

RANK_PATH = Path('predictions_shanghai_ranked.csv')
RAW_PATH = Path('Shanghaidata_final.csv')

SELECT_N = 30
Q = 4
REPEATS = 3
BASE_M = 1000
BASE_P = 160
BASE_G = 100

M_LIST = [100, 200, 400, 800, 1200, 1600]
P_LIST = [40, 80, 160, 320]
G_LIST = [50, 100, 200, 400]
SEEDS = list(range(REPEATS))


def seq_mean(s):
    if pd.isna(s):
        return 0.0
    try:
        arr = list(ast.literal_eval(str(s)))
        return float(np.mean(arr)) if arr else 0.0
    except Exception:
        return 0.0


def load_ranked_pool():
    rank = pd.read_csv(RANK_PATH).copy()
    raw = pd.read_csv(RAW_PATH).reset_index(drop=True)

    sort_col = 'score' if 'score' in rank.columns else 'prob'
    rank = rank.sort_values(sort_col, ascending=False).reset_index(drop=True)
    raw_rows = raw.iloc[rank['idx'].astype(int)].reset_index(drop=True)

    if 'd_mean' in rank.columns:
        d = pd.to_numeric(rank['d_mean'], errors='coerce').to_numpy()
    else:
        d = raw_rows['Demand'].apply(seq_mean).to_numpy()

    if 'c_mean' in rank.columns:
        c = pd.to_numeric(rank['c_mean'], errors='coerce').to_numpy()
    elif 'Traffic Congestion' in raw_rows.columns:
        c = raw_rows['Traffic Congestion'].apply(seq_mean).to_numpy()
    else:
        c = pd.to_numeric(raw_rows['noise'], errors='coerce').to_numpy()

    p = pd.to_numeric(raw_rows['Avg_House_Price'], errors='coerce')
    k = pd.to_numeric(raw_rows['Dist_km'], errors='coerce')

    d = pd.Series(d).fillna(pd.Series(d).median()).to_numpy(dtype=float)
    c = pd.Series(c).fillna(pd.Series(c).median()).to_numpy(dtype=float)
    p = p.fillna(p.median()).to_numpy(dtype=float)
    k = k.fillna(k.median()).to_numpy(dtype=float)

    ok = np.isfinite(d) & np.isfinite(c) & np.isfinite(p) & np.isfinite(k)
    return d[ok], c[ok], p[ok], k[ok]


D_ALL, C_ALL, P_ALL, K_ALL = load_ranked_pool()
N_REAL = len(D_ALL)
M_LIST = [m for m in M_LIST if SELECT_N <= m <= N_REAL]
BASE_M = min(BASE_M, N_REAL)

print(f'Using all ranked urban grids for empirical scaling: N_REAL={N_REAL}')
print(f'M_LIST={M_LIST}, P_LIST={P_LIST}, G_LIST={G_LIST}, repeats={REPEATS}')


class ComplexityProblem(Problem):
    def __init__(self, d, c, p, k):
        super().__init__(n_var=len(d), n_obj=4, xl=0.0, xu=1.0, type_var=float)
        self.d = d
        self.c = c
        self.p = p
        self.k = k

    def _evaluate(self, X, out, *args, **kwargs):
        Xb = (X >= 0.5).astype(np.int8)
        out['F'] = np.column_stack([
            -(Xb * self.d).sum(axis=1),
             (Xb * self.c).sum(axis=1),
             (Xb * self.p).sum(axis=1),
             (Xb * self.k).sum(axis=1),
        ])


class FixedKRepair(Repair):
    def __init__(self, K, importance=None, seed=0):
        super().__init__()
        self.K = int(K)
        self.importance = importance
        self.seed = seed

    def _do(self, problem, X, **kwargs):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X).copy()
        for i in range(len(X)):
            x = (X[i] >= 0.5).astype(np.int8)
            s = int(x.sum())
            if s > self.K:
                idx1 = np.where(x == 1)[0]
                n_drop = s - self.K
                if self.importance is None:
                    drop_idx = rng.choice(idx1, size=n_drop, replace=False)
                else:
                    order = np.argsort(self.importance[idx1], kind='mergesort')
                    drop_idx = idx1[order[:n_drop]]
                x[drop_idx] = 0
            elif s < self.K:
                idx0 = np.where(x == 0)[0]
                n_add = self.K - s
                if self.importance is None:
                    add_idx = rng.choice(idx0, size=n_add, replace=False)
                else:
                    order = np.argsort(-self.importance[idx0], kind='mergesort')
                    add_idx = idx0[order[:n_add]]
                x[add_idx] = 1
            X[i] = x
        return X


def run_once(M, P, G, seed):
    d = D_ALL[:M]
    c = C_ALL[:M]
    p = P_ALL[:M]
    k = K_ALL[:M]
    problem = ComplexityProblem(d, c, p, k)
    algo = NSGA2(
        pop_size=int(P),
        repair=FixedKRepair(SELECT_N, importance=d, seed=seed),
        eliminate_duplicates=False,
    )
    t0 = time.perf_counter()
    res = minimize(problem, algo, get_termination('n_gen', int(G)), seed=seed, verbose=False, save_history=False)
    runtime = time.perf_counter() - t0
    n_eval = getattr(getattr(res.algorithm, 'evaluator', None), 'n_eval', np.nan)
    return runtime, n_eval


records = []

for M in M_LIST:
    for seed in SEEDS:
        rt, ne = run_once(M, BASE_P, BASE_G, seed)
        records.append(dict(sweep='M', x_value=M, x_name='candidate_size_M', M=M, P=BASE_P, G=BASE_G, K=SELECT_N, seed=seed, runtime_sec=rt, n_eval=ne))
        print(f'[M] M={M:4d}, seed={seed}, runtime={rt:.3f}s', flush=True)

for P in P_LIST:
    for seed in SEEDS:
        rt, ne = run_once(BASE_M, P, BASE_G, seed)
        records.append(dict(sweep='P', x_value=P, x_name='population_size_P', M=BASE_M, P=P, G=BASE_G, K=SELECT_N, seed=seed, runtime_sec=rt, n_eval=ne))
        print(f'[P] P={P:4d}, seed={seed}, runtime={rt:.3f}s', flush=True)

for G in G_LIST:
    for seed in SEEDS:
        rt, ne = run_once(BASE_M, BASE_P, G, seed)
        records.append(dict(sweep='G', x_value=G, x_name='generation_G', M=BASE_M, P=BASE_P, G=G, K=SELECT_N, seed=seed, runtime_sec=rt, n_eval=ne))
        print(f'[G] G={G:4d}, seed={seed}, runtime={rt:.3f}s', flush=True)

raw_df = pd.DataFrame(records)
raw_df.to_csv(OUT_DIR / 'nsga_complexity_runtime_revised.csv', index=False)

summary = (
    raw_df.groupby(['sweep', 'x_name', 'x_value'], as_index=False)
          .agg(runtime_median=('runtime_sec', 'median'),
               runtime_mean=('runtime_sec', 'mean'),
               runtime_std=('runtime_sec', 'std'),
               runtime_q25=('runtime_sec', lambda x: np.percentile(x, 25)),
               runtime_q75=('runtime_sec', lambda x: np.percentile(x, 75)),
               n_runs=('runtime_sec', 'count'))
)
summary.to_csv(OUT_DIR / 'nsga_complexity_summary_revised.csv', index=False)
print(summary)


def panel_runtime(ax, sweep, xlabel, title):
    sub = summary[summary['sweep'] == sweep].sort_values('x_value')
    x = sub['x_value'].to_numpy(dtype=float)
    y = sub['runtime_median'].to_numpy(dtype=float)
    lo = sub['runtime_q25'].to_numpy(dtype=float)
    hi = sub['runtime_q75'].to_numpy(dtype=float)
    ax.plot(x, y, marker='o', linewidth=2.0, label='measured median')
    ax.fill_between(x, lo, hi, alpha=0.22, label='IQR')

    # Fit a simple trend to avoid misleading anchored theoretical curves.
    if len(x) >= 2:
        coef = np.polyfit(x, y, 1)
        ax.plot(x, np.polyval(coef, x), linestyle='--', linewidth=1.5, label='linear fit')

    ax.set_xlabel(xlabel)
    ax.set_ylabel('Runtime (s)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, frameon=True)


def complexity_cost(N, M, P=BASE_P, G=200, Q=4):
    N = np.asarray(N, dtype=float)
    M = np.asarray(M, dtype=float)
    return N * np.log2(np.maximum(M, 2)) + G * (P * M * np.log2(np.maximum(M, 2)) + Q * P ** 2)


def direct_cost(N, P=BASE_P, G=200, Q=4):
    N = np.asarray(N, dtype=float)
    return G * (P * N * np.log2(np.maximum(N, 2)) + Q * P ** 2)


fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4), dpi=180)

panel_runtime(axes[0, 0], 'M', 'Candidate set size M', '(a) Empirical runtime vs M')
panel_runtime(axes[0, 1], 'P', 'Population size P', '(b) Empirical runtime vs P')
panel_runtime(axes[1, 0], 'G', 'Number of generations G', '(c) Empirical runtime vs G')

ax = axes[1, 1]
N_grid = np.logspace(3, 7, 220)
for M_keep in [200, 500, 1000, 2000]:
    speedup = direct_cost(N_grid) / complexity_cost(N_grid, M_keep)
    ax.plot(N_grid, speedup, linewidth=2.0, label=f'retained M={M_keep}')
ax.axvline(N_REAL, color='gray', linestyle=':', linewidth=1.4, label=f'current N={N_REAL}')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Original urban grid size N')
ax.set_ylabel('Estimated speedup over direct NSGA-II')
ax.set_title('(d) Theoretical scalability of two-stage framework')
ax.grid(True, which='both', alpha=0.3)
ax.legend(fontsize=8, frameon=True)

fig.suptitle('NSGA-II stage complexity and two-stage scalability', fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.965])

old = OUT_DIR / 'nsga_complexity_combined.png'
if old.exists():
    backup = OUT_DIR / 'nsga_complexity_combined_previous.png'
    old.replace(backup)
    print(f'Backed up previous combined figure to {backup}')

combined = OUT_DIR / 'nsga_complexity_combined.png'
fig.savefig(combined, bbox_inches='tight')
fig.savefig(OUT_DIR / 'nsga_complexity_combined.svg', bbox_inches='tight')
plt.close(fig)

print(f'Saved revised combined figure: {combined}')
