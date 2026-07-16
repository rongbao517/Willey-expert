import ast
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


PROJECT = Path("/home/b5by/zhirong.b5by/work/willey revise")
OUT_DIR = PROJECT / "nsga_complexity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANK_PATH = PROJECT / "predictions_shanghai_ranked.csv"
RAW_PATH = PROJECT / "Shanghaidata_final.csv"

K_SELECTED = 30
Q_OBJECTIVES = 4

STAGE1_REPEATS = 3
STAGE2_REPEATS = 3
COMPONENT_REPEATS = 5

STAGE1_KEEP_M = 1000
BASE_M = 1000
BASE_P = 160
BASE_G = 30

N_LIST = [1_000, 10_000, 100_000, 1_000_000, 5_000_000]
M_LIST = [500, 1_000, 2_000, 5_000, 10_000]
P_LIST = [80, 160, 320, 640, 1280]
G_LIST = [20, 40, 80, 160]


def seq_mean(value):
    if pd.isna(value):
        return 0.0
    try:
        arr = list(ast.literal_eval(str(value)))
        return float(np.mean(arr)) if arr else 0.0
    except Exception:
        return 0.0


def load_empirical_pool():
    rank = pd.read_csv(RANK_PATH).copy()
    raw = pd.read_csv(RAW_PATH).reset_index(drop=True)

    sort_col = "score" if "score" in rank.columns else "prob"
    rank = rank.sort_values(sort_col, ascending=False).reset_index(drop=True)
    raw_rows = raw.iloc[rank["idx"].astype(int)].reset_index(drop=True)

    if "d_mean" in rank.columns:
        demand = pd.to_numeric(rank["d_mean"], errors="coerce")
    else:
        demand = raw_rows["Demand"].apply(seq_mean)

    if "c_mean" in rank.columns:
        noise = pd.to_numeric(rank["c_mean"], errors="coerce")
    elif "Traffic Congestion" in raw_rows.columns:
        noise = raw_rows["Traffic Congestion"].apply(seq_mean)
    else:
        noise = pd.to_numeric(raw_rows["noise"], errors="coerce")

    price = pd.to_numeric(raw_rows["Avg_House_Price"], errors="coerce")
    distance = pd.to_numeric(raw_rows["Dist_km"], errors="coerce")

    data = pd.DataFrame(
        {
            "demand": demand,
            "noise": noise,
            "price": price,
            "distance": distance,
        }
    )
    data = data.apply(lambda s: s.fillna(s.median()), axis=0)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    return (
        data["demand"].to_numpy(float),
        data["noise"].to_numpy(float),
        data["price"].to_numpy(float),
        data["distance"].to_numpy(float),
    )


D_EMP, C_EMP, P_EMP, K_EMP = load_empirical_pool()
N_REAL = len(D_EMP)


def sample_pool(size, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N_REAL, size=size)
    return D_EMP[idx], C_EMP[idx], P_EMP[idx], K_EMP[idx]


def minmax_score(values, invert=False):
    values = np.asarray(values, dtype=float)
    lo = np.nanmin(values)
    hi = np.nanmax(values)
    scaled = (values - lo) / max(hi - lo, 1e-12)
    return 1.0 - scaled if invert else scaled


def stage1_screening_once(N, keep_m, seed):
    d, c, p, k = sample_pool(N, seed)
    start = time.perf_counter()
    score = (
        0.45 * minmax_score(d, invert=False)
        + 0.25 * minmax_score(c, invert=True)
        + 0.15 * minmax_score(p, invert=True)
        + 0.15 * minmax_score(k, invert=True)
    )
    keep = min(keep_m, N)
    idx = np.argpartition(score, -keep)[-keep:]
    idx = idx[np.argsort(score[idx])[::-1]]
    elapsed = time.perf_counter() - start
    return elapsed, len(idx)


class LocationProblem(Problem):
    def __init__(self, d, c, p, k):
        super().__init__(n_var=len(d), n_obj=Q_OBJECTIVES, xl=0.0, xu=1.0, type_var=float)
        self.d = d
        self.c = c
        self.p = p
        self.k = k

    def _evaluate(self, X, out, *args, **kwargs):
        Xb = (X >= 0.5).astype(np.int8)
        out["F"] = np.column_stack(
            [
                -(Xb * self.d).sum(axis=1),
                (Xb * self.c).sum(axis=1),
                (Xb * self.p).sum(axis=1),
                (Xb * self.k).sum(axis=1),
            ]
        )


class FixedKRepair(Repair):
    def __init__(self, selected_k, importance=None, seed=0):
        super().__init__()
        self.selected_k = int(selected_k)
        self.importance = importance
        self.seed = seed

    def _do(self, problem, X, **kwargs):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X).copy()
        for i in range(len(X)):
            x = (X[i] >= 0.5).astype(np.int8)
            selected = int(x.sum())
            if selected > self.selected_k:
                idx1 = np.where(x == 1)[0]
                n_drop = selected - self.selected_k
                if self.importance is None:
                    drop_idx = rng.choice(idx1, size=n_drop, replace=False)
                else:
                    order = np.argsort(self.importance[idx1], kind="mergesort")
                    drop_idx = idx1[order[:n_drop]]
                x[drop_idx] = 0
            elif selected < self.selected_k:
                idx0 = np.where(x == 0)[0]
                n_add = self.selected_k - selected
                if self.importance is None:
                    add_idx = rng.choice(idx0, size=n_add, replace=False)
                else:
                    order = np.argsort(-self.importance[idx0], kind="mergesort")
                    add_idx = idx0[order[:n_add]]
                x[add_idx] = 1
            X[i] = x
        return X


def run_nsga_once(candidate_m, pop_size, generations, seed):
    d, c, p, k = sample_pool(candidate_m, 10_000 + seed + candidate_m)
    problem = LocationProblem(d, c, p, k)
    algorithm = NSGA2(
        pop_size=int(pop_size),
        repair=FixedKRepair(K_SELECTED, importance=d, seed=seed),
        eliminate_duplicates=False,
    )
    start = time.perf_counter()
    res = minimize(
        problem,
        algorithm,
        get_termination("n_gen", int(generations)),
        seed=seed,
        verbose=False,
        save_history=False,
    )
    elapsed = time.perf_counter() - start
    n_eval = getattr(getattr(res.algorithm, "evaluator", None), "n_eval", np.nan)
    return elapsed, n_eval


def repair_and_evaluate_once(candidate_m, pop_size, seed):
    d, c, p, k = sample_pool(candidate_m, 20_000 + seed + candidate_m)
    rng = np.random.default_rng(30_000 + seed)
    X = rng.random((pop_size, candidate_m))
    problem = LocationProblem(d, c, p, k)
    repair = FixedKRepair(K_SELECTED, importance=d, seed=seed)
    start = time.perf_counter()
    Xr = repair._do(problem, X)
    out = {}
    problem._evaluate(Xr, out)
    elapsed = time.perf_counter() - start
    return elapsed


def nd_sort_once(pop_size, seed):
    rng = np.random.default_rng(40_000 + seed)
    F = rng.random((pop_size, Q_OBJECTIVES))
    start = time.perf_counter()
    NonDominatedSorting().do(F, only_non_dominated_front=False)
    return time.perf_counter() - start


def crowding_distance(F):
    F = np.asarray(F, dtype=float)
    n, m = F.shape
    cd = np.zeros(n)
    if n <= 2:
        cd[:] = np.inf
        return cd
    for j in range(m):
        order = np.argsort(F[:, j], kind="mergesort")
        cd[order[0]] = np.inf
        cd[order[-1]] = np.inf
        span = F[order[-1], j] - F[order[0], j]
        if span > 1e-12:
            cd[order[1:-1]] += (F[order[2:], j] - F[order[:-2], j]) / span
    return cd


def crowding_once(pop_size, seed):
    rng = np.random.default_rng(50_000 + seed)
    F = rng.random((pop_size, Q_OBJECTIVES))
    start = time.perf_counter()
    crowding_distance(F)
    return time.perf_counter() - start


def median_summary(df, group_cols):
    return (
        df.groupby(group_cols, as_index=False)
        .agg(
            runtime_median=("runtime_sec", "median"),
            runtime_mean=("runtime_sec", "mean"),
            runtime_std=("runtime_sec", "std"),
            runtime_q25=("runtime_sec", lambda x: np.percentile(x, 25)),
            runtime_q75=("runtime_sec", lambda x: np.percentile(x, 75)),
            n_runs=("runtime_sec", "count"),
        )
        .sort_values(group_cols)
    )


def fit_exponent(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = (x > 0) & (y > 0)
    if mask.sum() < 2:
        return np.nan
    return float(np.polyfit(np.log10(x[mask]), np.log10(y[mask]), 1)[0])


def run_experiments():
    print(f"Empirical base pool: N_REAL={N_REAL}")
    print(f"Stage-1 N_LIST={N_LIST}, retained M={STAGE1_KEEP_M}")
    print(f"Stage-2 M_LIST={M_LIST}, P_LIST={P_LIST}, G_LIST={G_LIST}")

    stage1_records = []
    for N in N_LIST:
        for seed in range(STAGE1_REPEATS):
            runtime, retained = stage1_screening_once(N, STAGE1_KEEP_M, seed)
            stage1_records.append(
                {
                    "experiment": "stage1_screening",
                    "N": N,
                    "retained_M": retained,
                    "seed": seed,
                    "runtime_sec": runtime,
                }
            )
            print(f"[Stage1] N={N:>8}, seed={seed}, runtime={runtime:.4f}s", flush=True)

    stage2_records = []
    for M in M_LIST:
        for seed in range(STAGE2_REPEATS):
            runtime, n_eval = run_nsga_once(M, BASE_P, BASE_G, seed)
            stage2_records.append(
                {
                    "sweep": "M",
                    "x_value": M,
                    "M": M,
                    "P": BASE_P,
                    "G": BASE_G,
                    "seed": seed,
                    "runtime_sec": runtime,
                    "runtime_per_gen": runtime / BASE_G,
                    "n_eval": n_eval,
                }
            )
            print(f"[Stage2-M] M={M:>5}, runtime/gen={runtime / BASE_G:.4f}s", flush=True)

    for P in P_LIST:
        for seed in range(STAGE2_REPEATS):
            runtime, n_eval = run_nsga_once(BASE_M, P, BASE_G, seed)
            stage2_records.append(
                {
                    "sweep": "P",
                    "x_value": P,
                    "M": BASE_M,
                    "P": P,
                    "G": BASE_G,
                    "seed": seed,
                    "runtime_sec": runtime,
                    "runtime_per_gen": runtime / BASE_G,
                    "n_eval": n_eval,
                }
            )
            print(f"[Stage2-P] P={P:>5}, runtime/gen={runtime / BASE_G:.4f}s", flush=True)

    for G in G_LIST:
        for seed in range(STAGE2_REPEATS):
            runtime, n_eval = run_nsga_once(BASE_M, BASE_P, G, seed)
            stage2_records.append(
                {
                    "sweep": "G",
                    "x_value": G,
                    "M": BASE_M,
                    "P": BASE_P,
                    "G": G,
                    "seed": seed,
                    "runtime_sec": runtime,
                    "runtime_per_gen": runtime / G,
                    "n_eval": n_eval,
                }
            )
            print(f"[Stage2-G] G={G:>5}, runtime={runtime:.4f}s", flush=True)

    component_records = []
    for P in P_LIST:
        for seed in range(COMPONENT_REPEATS):
            component_records.append(
                {
                    "component": "repair+evaluation",
                    "P": P,
                    "M": BASE_M,
                    "seed": seed,
                    "runtime_sec": repair_and_evaluate_once(BASE_M, P, seed),
                }
            )
            component_records.append(
                {
                    "component": "non-dominated sorting",
                    "P": P,
                    "M": BASE_M,
                    "seed": seed,
                    "runtime_sec": nd_sort_once(P, seed),
                }
            )
            component_records.append(
                {
                    "component": "crowding distance",
                    "P": P,
                    "M": BASE_M,
                    "seed": seed,
                    "runtime_sec": crowding_once(P, seed),
                }
            )
        print(f"[Components] P={P:>5} done", flush=True)

    stage1_df = pd.DataFrame(stage1_records)
    stage2_df = pd.DataFrame(stage2_records)
    comp_df = pd.DataFrame(component_records)

    stage1_summary = median_summary(stage1_df, ["N", "retained_M"])
    stage2_summary = median_summary(stage2_df, ["sweep", "x_value"])
    comp_summary = median_summary(comp_df, ["component", "P"])

    stage1_df.to_csv(OUT_DIR / "stage1_screening_runtime.csv", index=False)
    stage1_summary.to_csv(OUT_DIR / "stage1_screening_summary.csv", index=False)
    stage2_df.to_csv(OUT_DIR / "stage2_nsga_runtime.csv", index=False)
    stage2_summary.to_csv(OUT_DIR / "stage2_nsga_summary.csv", index=False)
    comp_df.to_csv(OUT_DIR / "nsga_component_runtime.csv", index=False)
    comp_summary.to_csv(OUT_DIR / "nsga_component_summary.csv", index=False)

    return stage1_summary, stage2_summary, comp_summary


def add_loglog_panel(ax, x, y, y_low, y_high, xlabel, ylabel, title):
    exponent = fit_exponent(x, y)
    ax.plot(x, y, marker="o", linewidth=2.0, label=f"median, slope={exponent:.2f}")
    ax.fill_between(x, y_low, y_high, alpha=0.22, label="IQR")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=True)


def make_figure(stage1_summary, stage2_summary, comp_summary):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=180)

    x = stage1_summary["N"].to_numpy(float)
    y = stage1_summary["runtime_median"].to_numpy(float)
    lo = stage1_summary["runtime_q25"].to_numpy(float)
    hi = stage1_summary["runtime_q75"].to_numpy(float)
    add_loglog_panel(
        axes[0, 0],
        x,
        y,
        lo,
        hi,
        "Original urban grid size N",
        "Screening runtime (s)",
        "(a) Stage-1 candidate screening",
    )

    sub = stage2_summary[stage2_summary["sweep"] == "M"].sort_values("x_value")
    x = sub["x_value"].to_numpy(float)
    y = sub["runtime_median"].to_numpy(float) / BASE_G
    lo = sub["runtime_q25"].to_numpy(float) / BASE_G
    hi = sub["runtime_q75"].to_numpy(float) / BASE_G
    add_loglog_panel(
        axes[0, 1],
        x,
        y,
        lo,
        hi,
        "Retained candidate set size M",
        "Runtime per generation (s)",
        "(b) Stage-2 NSGA-II vs M",
    )

    sub = stage2_summary[stage2_summary["sweep"] == "P"].sort_values("x_value")
    x = sub["x_value"].to_numpy(float)
    y = sub["runtime_median"].to_numpy(float) / BASE_G
    lo = sub["runtime_q25"].to_numpy(float) / BASE_G
    hi = sub["runtime_q75"].to_numpy(float) / BASE_G
    add_loglog_panel(
        axes[1, 0],
        x,
        y,
        lo,
        hi,
        "Population size P",
        "Runtime per generation (s)",
        "(c) Stage-2 NSGA-II vs P",
    )

    ax = axes[1, 1]
    for component in ["repair+evaluation", "non-dominated sorting", "crowding distance"]:
        sub = comp_summary[comp_summary["component"] == component].sort_values("P")
        x = sub["P"].to_numpy(float)
        y = sub["runtime_median"].to_numpy(float)
        exponent = fit_exponent(x, y)
        ax.plot(x, y, marker="o", linewidth=2.0, label=f"{component}, slope={exponent:.2f}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Population size P")
    ax.set_ylabel("Component runtime per call (s)")
    ax.set_title("(d) Component-wise NSGA-II profiling")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=True)

    fig.suptitle("Stage-wise scalability analysis of the two-stage NSGA-II framework", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.965])

    for ext in ["png", "svg"]:
        current = OUT_DIR / f"nsga_complexity_combined.{ext}"
        if current.exists():
            backup = OUT_DIR / f"nsga_complexity_combined_before_stagewise.{ext}"
            current.replace(backup)
            print(f"Backed up {current.name} to {backup.name}")

    fig.savefig(OUT_DIR / "nsga_complexity_combined.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "nsga_complexity_combined.svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "stagewise_scalability_analysis.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "stagewise_scalability_analysis.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    s1, s2, comp = run_experiments()
    make_figure(s1, s2, comp)
    print("Saved final figure:")
    print(OUT_DIR / "nsga_complexity_combined.png")
    print(OUT_DIR / "nsga_complexity_combined.svg")
