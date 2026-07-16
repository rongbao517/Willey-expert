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


PROJECT = Path("/home/b5by/zhirong.b5by/work/willey revise")
OUT_DIR = PROJECT / "nsga_complexity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANK_PATH = PROJECT / "predictions_shanghai_ranked.csv"
RAW_PATH = PROJECT / "Shanghaidata_final.csv"

K_SELECTED = 30
RETAINED_M = 1000
POP_SIZE = 160
N_GEN = 30
REPEATS = 3
N_LIST = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000]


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

    demand = pd.to_numeric(rank["d_mean"], errors="coerce") if "d_mean" in rank.columns else raw_rows["Demand"].apply(seq_mean)
    if "c_mean" in rank.columns:
        noise = pd.to_numeric(rank["c_mean"], errors="coerce")
    elif "Traffic Congestion" in raw_rows.columns:
        noise = raw_rows["Traffic Congestion"].apply(seq_mean)
    else:
        noise = pd.to_numeric(raw_rows["noise"], errors="coerce")

    price = pd.to_numeric(raw_rows["Avg_House_Price"], errors="coerce")
    distance = pd.to_numeric(raw_rows["Dist_km"], errors="coerce")
    data = pd.DataFrame({"d": demand, "c": noise, "p": price, "k": distance})
    data = data.apply(lambda s: s.fillna(s.median()), axis=0)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    return data["d"].to_numpy(float), data["c"].to_numpy(float), data["p"].to_numpy(float), data["k"].to_numpy(float)


D_EMP, C_EMP, P_EMP, K_EMP = load_empirical_pool()
N_REAL = len(D_EMP)


def sample_city(N, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N_REAL, size=N)
    return D_EMP[idx], C_EMP[idx], P_EMP[idx], K_EMP[idx]


def minmax(values, invert=False):
    values = np.asarray(values, dtype=float)
    lo = values.min()
    hi = values.max()
    scaled = (values - lo) / max(hi - lo, 1e-12)
    return 1.0 - scaled if invert else scaled


def stage1_top_m(d, c, p, k, retained_m):
    start = time.perf_counter()
    score = (
        0.45 * minmax(d)
        + 0.25 * minmax(c, invert=True)
        + 0.15 * minmax(p, invert=True)
        + 0.15 * minmax(k, invert=True)
    )
    keep = min(retained_m, len(score))
    idx = np.argpartition(score, -keep)[-keep:]
    idx = idx[np.argsort(score[idx])[::-1]]
    elapsed = time.perf_counter() - start
    return idx, elapsed


class LocationProblem(Problem):
    def __init__(self, d, c, p, k):
        super().__init__(n_var=len(d), n_obj=4, xl=0.0, xu=1.0, type_var=float)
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
    def __init__(self, selected_k, importance, seed):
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
                order = np.argsort(self.importance[idx1], kind="mergesort")
                x[idx1[order[:n_drop]]] = 0
            elif selected < self.selected_k:
                idx0 = np.where(x == 0)[0]
                n_add = self.selected_k - selected
                if len(idx0) < n_add:
                    add_idx = idx0
                else:
                    # This branch is rarely used after random initialization, but keeps
                    # the repair well-defined for all generated offspring.
                    add_idx = rng.choice(idx0, size=n_add, replace=False)
                x[add_idx] = 1
            X[i] = x
        return X


def run_nsga(d, c, p, k, seed):
    problem = LocationProblem(d, c, p, k)
    algorithm = NSGA2(
        pop_size=POP_SIZE,
        repair=FixedKRepair(K_SELECTED, importance=d, seed=seed),
        eliminate_duplicates=False,
    )
    start = time.perf_counter()
    minimize(problem, algorithm, get_termination("n_gen", N_GEN), seed=seed, verbose=False, save_history=False)
    return time.perf_counter() - start


def direct_vs_twostage_once(N, seed):
    d, c, p, k = sample_city(N, seed)

    direct_runtime = run_nsga(d, c, p, k, seed)

    idx, screening_runtime = stage1_top_m(d, c, p, k, RETAINED_M)
    nsga_runtime = run_nsga(d[idx], c[idx], p[idx], k[idx], 1000 + seed)
    twostage_runtime = screening_runtime + nsga_runtime

    return direct_runtime, screening_runtime, nsga_runtime, twostage_runtime


def run_experiment():
    print(f"Empirical base pool N_REAL={N_REAL}")
    print(f"Direct baseline: NSGA-II over full N, P={POP_SIZE}, G={N_GEN}, K={K_SELECTED}")
    print(f"Two-stage: screening N -> retained M={RETAINED_M}, then same NSGA-II")

    rows = []
    for N in N_LIST:
        for seed in range(REPEATS):
            direct, screening, nsga_m, twostage = direct_vs_twostage_once(N, seed)
            rows.append(
                {
                    "N": N,
                    "seed": seed,
                    "direct_runtime_sec": direct,
                    "stage1_screening_sec": screening,
                    "stage2_retained_nsga_sec": nsga_m,
                    "twostage_runtime_sec": twostage,
                    "speedup_direct_over_twostage": direct / max(twostage, 1e-12),
                    "retained_M": min(RETAINED_M, N),
                    "P": POP_SIZE,
                    "G": N_GEN,
                    "K": K_SELECTED,
                }
            )
            print(
                f"[N={N:>6}, seed={seed}] direct={direct:.3f}s, "
                f"two-stage={twostage:.3f}s, speedup={direct / max(twostage, 1e-12):.2f}x",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "direct_vs_twostage_runtime.csv", index=False)

    summary = (
        df.groupby("N", as_index=False)
        .agg(
            direct_median=("direct_runtime_sec", "median"),
            direct_q25=("direct_runtime_sec", lambda x: np.percentile(x, 25)),
            direct_q75=("direct_runtime_sec", lambda x: np.percentile(x, 75)),
            twostage_median=("twostage_runtime_sec", "median"),
            twostage_q25=("twostage_runtime_sec", lambda x: np.percentile(x, 25)),
            twostage_q75=("twostage_runtime_sec", lambda x: np.percentile(x, 75)),
            stage1_median=("stage1_screening_sec", "median"),
            stage2_median=("stage2_retained_nsga_sec", "median"),
            speedup_median=("speedup_direct_over_twostage", "median"),
            speedup_q25=("speedup_direct_over_twostage", lambda x: np.percentile(x, 25)),
            speedup_q75=("speedup_direct_over_twostage", lambda x: np.percentile(x, 75)),
            n_runs=("seed", "count"),
        )
    )
    summary.to_csv(OUT_DIR / "direct_vs_twostage_summary.csv", index=False)
    print(summary)
    return summary


def fit_power(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = (x > 0) & (y > 0)
    return float(np.polyfit(np.log10(x[mask]), np.log10(y[mask]), 1)[0])


def load_csv_or_empty(path):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def plot(summary):
    stage2 = load_csv_or_empty(OUT_DIR / "stage2_nsga_summary.csv")
    comp = load_csv_or_empty(OUT_DIR / "nsga_component_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6), dpi=180)

    ax = axes[0, 0]
    x = summary["N"].to_numpy(float)
    yd = summary["direct_median"].to_numpy(float)
    yt = summary["twostage_median"].to_numpy(float)
    ax.plot(x, yd, marker="o", linewidth=2, label=f"direct NSGA-II, slope={fit_power(x, yd):.2f}")
    ax.fill_between(x, summary["direct_q25"], summary["direct_q75"], alpha=0.18)
    ax.plot(x, yt, marker="o", linewidth=2, label=f"two-stage, slope={fit_power(x, yt):.2f}")
    ax.fill_between(x, summary["twostage_q25"], summary["twostage_q75"], alpha=0.18)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Original urban grid size N")
    ax.set_ylabel("Runtime (s)")
    ax.set_title("(a) Direct NSGA-II vs two-stage framework")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=True)

    ax = axes[0, 1]
    speed = summary["speedup_median"].to_numpy(float)
    ax.plot(x, speed, marker="o", linewidth=2, color="tab:green", label="measured speedup")
    ax.fill_between(x, summary["speedup_q25"], summary["speedup_q75"], alpha=0.20, color="tab:green")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Original urban grid size N")
    ax.set_ylabel("Speedup: direct / two-stage")
    ax.set_title("(b) Speedup grows with city scale")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=True)

    ax = axes[1, 0]
    if not stage2.empty:
        sub = stage2[stage2["sweep"] == "M"].sort_values("x_value")
        xs = sub["x_value"].to_numpy(float)
        ys = sub["runtime_median"].to_numpy(float) / 30.0
        ax.plot(xs, ys, marker="o", linewidth=2, label=f"Stage-2 vs M, slope={fit_power(xs, ys):.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel("Retained candidate set size M")
    ax.set_ylabel("Runtime per generation (s)")
    ax.set_title("(c) NSGA-II cost after screening")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=True)

    ax = axes[1, 1]
    if not comp.empty:
        for component in ["repair+evaluation", "non-dominated sorting", "crowding distance"]:
            sub = comp[comp["component"] == component].sort_values("P")
            xs = sub["P"].to_numpy(float)
            ys = sub["runtime_median"].to_numpy(float)
            ax.plot(xs, ys, marker="o", linewidth=2, label=f"{component}, slope={fit_power(xs, ys):.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Population size P")
    ax.set_ylabel("Component runtime per call (s)")
    ax.set_title("(d) NSGA-II component profiling")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=True)

    fig.suptitle("Scalability evidence for the two-stage NSGA-II framework", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.965])

    for ext in ["png", "svg"]:
        current = OUT_DIR / f"nsga_complexity_combined.{ext}"
        if current.exists():
            current.replace(OUT_DIR / f"nsga_complexity_combined_before_direct_baseline.{ext}")
    fig.savefig(OUT_DIR / "nsga_complexity_combined.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "nsga_complexity_combined.svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "direct_vs_twostage_scalability.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "direct_vs_twostage_scalability.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    summary_df = run_experiment()
    plot(summary_df)
    print("Saved final combined figure with direct baseline:")
    print(OUT_DIR / "nsga_complexity_combined.svg")
