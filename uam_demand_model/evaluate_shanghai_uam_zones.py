# -*- coding: utf-8 -*-
"""Visualize the K-zone OD model results (true vs predicted, test set)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()
    run_dir = BASE_DIR / "save" / args.run

    gt_log = np.load(run_dir / "ShanghaiUAM_1_groundtruth.npy")
    pred_log = np.load(run_dir / "ShanghaiUAM_1_prediction.npy")
    gt = np.expm1(gt_log)
    pred = np.expm1(pred_log)
    pred[pred < 0] = 0

    nz = gt > 1e-5
    r2 = 1 - np.sum((gt[nz] - pred[nz]) ** 2) / np.sum((gt[nz] - gt[nz].mean()) ** 2)
    pcc = np.corrcoef(gt[nz].flatten(), pred[nz].flatten())[0, 1]
    print(f"R2={r2:.3f}  PCC={pcc:.3f}")

    meta = pd.read_csv(BASE_DIR / "shanghai_od_meta.csv")
    n_test = gt.shape[0]
    ts_test = pd.to_datetime(meta["timestamp"].to_numpy()[-n_test:])

    # Figure 1: aggregate
    fig, ax = plt.subplots(figsize=(11, 4), dpi=150)
    ax.plot(ts_test, gt.sum(axis=(1, 2)), label="true", marker="o", ms=3, lw=1.3)
    ax.plot(ts_test, pred.sum(axis=(1, 2)), label="predicted", marker="x", ms=3, lw=1.3)
    ax.set_title(f"Test set (04-28..04-30): aggregate OD demand, K={args.k} zones, true vs predicted")
    ax.set_ylabel(f"trips/30min (summed over {args.k}x{args.k} zone pairs)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "zones_eval_1_aggregate.png")
    plt.close(fig)

    # Figure 2: scatter
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    ax.scatter(gt[nz], pred[nz], s=10, alpha=0.3)
    lim = max(gt[nz].max(), pred[nz].max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", lw=1, label="y = x")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("True OD demand (trips/30min)")
    ax.set_ylabel("Predicted OD demand (trips/30min)")
    ax.set_title(f"Test set: true vs predicted (K={args.k} zone-pairs x bins, n={nz.sum()})\nR2={r2:.3f}  PCC={pcc:.3f}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "zones_eval_2_scatter.png")
    plt.close(fig)

    # Figure 3: top-4 zone-pairs by volume
    pair_totals = gt.sum(axis=0)
    top = np.dstack(np.unravel_index(np.argsort(-pair_totals.ravel())[:4], pair_totals.shape))[0]
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), dpi=150, sharex=True)
    for ax, (i, j) in zip(axes, top):
        ax.plot(ts_test, gt[:, i, j], label="true", marker="o", ms=3, lw=1.2)
        ax.plot(ts_test, pred[:, i, j], label="predicted", marker="x", ms=3, lw=1.2)
        ax.set_title(f"zone {i} -> zone {j}", fontsize=10)
        ax.set_ylabel("trips/30min")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("time")
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "zones_eval_3_top_pairs.png")
    plt.close(fig)

    print("saved zones_eval_1/2/3.png")


if __name__ == "__main__":
    main()
