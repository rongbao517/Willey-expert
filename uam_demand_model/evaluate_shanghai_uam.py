# -*- coding: utf-8 -*-
"""
Evaluate the trained Shanghai UAM OD model on the held-out test set
(2015-04-28..30, last 144 30-min bins): true vs predicted OD demand,
plus the standard error metrics already computed by the training script.

Picks the most recently modified `save/pred_shanghai_uam_od_*` run unless
--run is given explicitly.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent))
import Metrics

BASE_DIR = Path(__file__).parent
WILLEY_DIR = BASE_DIR.parent


def find_latest_run(save_dir):
    runs = sorted(save_dir.glob("pred_*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError(f"No runs found under {save_dir}")
    return runs[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, default=None, help="run dir name under save/; default = most recent")
    args = ap.parse_args()

    save_dir = BASE_DIR / "save"
    run_dir = save_dir / args.run if args.run else find_latest_run(save_dir)
    print(f"using run: {run_dir}")

    config = json.loads((run_dir / "config.json").read_text())
    model_name = f"ShanghaiUAM_{config['timestep_out']}"

    gt_log = np.load(run_dir / f"{model_name}_groundtruth.npy")   # (n_test, N, N), log1p space
    pred_log = np.load(run_dir / f"{model_name}_prediction.npy")  # (n_test, N, N), log1p space
    print("groundtruth shape", gt_log.shape, "prediction shape", pred_log.shape)

    gt = np.expm1(gt_log)
    pred = np.expm1(pred_log)
    pred[pred < 0] = 0

    # ---- metrics (recomputed fresh here; mirrors training script's metric_bundle) ----
    log_mse, log_rmse, log_mae, log_mape = Metrics.evaluate(gt_log.copy(), pred_log.copy())
    orig_mse, orig_rmse, orig_mae, orig_mape = Metrics.evaluate(gt.copy(), pred.copy())

    nonzero = gt > 1e-5
    r2 = 1 - np.sum((gt[nonzero] - pred[nonzero]) ** 2) / np.sum((gt[nonzero] - gt[nonzero].mean()) ** 2)
    pcc = np.corrcoef(gt[nonzero].flatten(), pred[nonzero].flatten())[0, 1]

    metrics_table = pd.DataFrame(
        {
            "space": ["log1p(demand)", "log1p(demand)", "log1p(demand)", "log1p(demand)",
                      "original (trip count)", "original (trip count)", "original (trip count)",
                      "original (trip count)", "original (trip count)", "original (trip count)"],
            "metric": ["MSE", "RMSE", "MAE", "MAPE(%)", "MSE", "RMSE", "MAE", "MAPE(%)", "R2", "PCC"],
            "value": [log_mse, log_rmse, log_mae, log_mape,
                      orig_mse, orig_rmse, orig_mae, orig_mape, r2, pcc],
        }
    )
    metrics_table.to_csv(BASE_DIR / "test_metrics.csv", index=False)
    print(metrics_table.to_string(index=False))

    # ---- meta: map test bins back to real timestamps ----
    meta = pd.read_csv(WILLEY_DIR / "uam_demand_model" / "shanghai_od_meta.csv")
    n_test = gt.shape[0]
    test_ts = pd.to_datetime(meta["timestamp"].to_numpy()[-n_test:])
    grid_ids = [int(g) for g in meta["grid_ids"].iloc[0].split(",")]

    # ============================================================
    # Figure 1: aggregate OD demand (summed over all 30x30 pairs), true vs pred
    # ============================================================
    agg_true = gt.sum(axis=(1, 2))
    agg_pred = pred.sum(axis=(1, 2))
    fig, ax = plt.subplots(figsize=(11, 4), dpi=150)
    ax.plot(test_ts, agg_true, label="true", lw=1.5, marker="o", ms=3)
    ax.plot(test_ts, agg_pred, label="predicted", lw=1.5, marker="x", ms=3)
    ax.set_ylabel("Total OD trips / 30min\n(summed over 30x30 site pairs)")
    ax.set_title(f"Test set (04-28..04-30): aggregate OD demand, true vs predicted\nrun={run_dir.name}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "eval_1_aggregate_true_vs_pred.png")
    plt.close(fig)

    # ============================================================
    # Figure 2: scatter, all (test_bin, i, j) points pooled
    # ============================================================
    flat_true = gt.flatten()
    flat_pred = pred.flatten()
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    ax.scatter(flat_true, flat_pred, s=4, alpha=0.15)
    lim = max(flat_true.max(), flat_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", lw=1, label="y = x")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("True OD demand (trips/30min)")
    ax.set_ylabel("Predicted OD demand (trips/30min)")
    ax.set_title(f"Test set: true vs predicted (all site-pairs x bins, n={flat_true.size})\nPCC={pcc:.3f}  R2={r2:.3f}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "eval_2_scatter_true_vs_pred.png")
    plt.close(fig)

    # ============================================================
    # Figure 3: time series for the top-3 highest-volume OD pairs
    # ============================================================
    pair_totals = gt.sum(axis=0)  # (N, N)
    top_pairs = np.dstack(np.unravel_index(np.argsort(-pair_totals.ravel())[:3], pair_totals.shape))[0]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), dpi=150, sharex=True)
    for ax, (i, j) in zip(axes, top_pairs):
        ax.plot(test_ts, gt[:, i, j], label="true", lw=1.3, marker="o", ms=3)
        ax.plot(test_ts, pred[:, i, j], label="predicted", lw=1.3, marker="x", ms=3)
        ax.set_title(f"OD pair: site {grid_ids[i]} -> site {grid_ids[j]}", fontsize=10)
        ax.set_ylabel("trips/30min")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("time")
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "eval_3_top_pairs_timeseries.png")
    plt.close(fig)

    # ============================================================
    # Figure 4: error distribution (original space, nonzero true demand)
    # ============================================================
    err = (pred - gt)[nonzero]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.hist(err, bins=60, color="#4C72B0", alpha=0.8)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Prediction error (predicted - true), trips/30min")
    ax.set_ylabel("Count")
    ax.set_title(f"Test set error distribution (nonzero-demand pairs, n={err.size})\nmean={err.mean():.3f}  std={err.std():.3f}")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "eval_4_error_distribution.png")
    plt.close(fig)

    print("\nsaved: eval_1_aggregate_true_vs_pred.png, eval_2_scatter_true_vs_pred.png, "
          "eval_3_top_pairs_timeseries.png, eval_4_error_distribution.png, test_metrics.csv")


if __name__ == "__main__":
    main()
