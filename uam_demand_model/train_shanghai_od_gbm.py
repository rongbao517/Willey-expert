# -*- coding: utf-8 -*-
"""
Gradient-boosted-tree baseline for K-zone OD demand prediction -- a
completely different modeling paradigm from the GRU/ASTT deep nets, using
sklearn's HistGradientBoostingRegressor (LightGBM-like, histogram-based
boosting; xgboost/lightgbm aren't installed on this node).

Same pooling trick as the GRU: one shared model trained across all K*K
pairs and all time windows (not one model per pair), so with K=10 there
are ~100x more training ROWS than there are windows, even though it's a
single flat regressor rather than a shared-weight recurrent net.

Features per (pair, time) sample: the 48-step lookback as raw lag values,
plus sin/cos time-of-day and sin/cos day-of-week (same context signal the
ASTT context channels used, cheap to add here since trees don't care about
input structure the way a graph net does).
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

BASE_DIR = Path(__file__).parent
GLOBAL_START = pd.Timestamp("2015-04-01 00:00:00")
BINS_PER_DAY = 48
TRAIN_END = 1104
VAL_END = 1248
LOOKBACK = 48

# compressed-bin -> real timestamp map (mirrors extract_shanghai_od_matrix.py,
# 04-18 dropped) so time-of-day/day-of-week features are computed correctly
def compressed_timestamps(n_bins_full=1440, missing_start=816, missing_end=864, bin_minutes=30):
    full_ts = [GLOBAL_START + pd.Timedelta(minutes=bin_minutes * b) for b in range(n_bins_full)]
    return [t for b, t in enumerate(full_ts) if not (missing_start <= b < missing_end)]


def build_rows(od, ts, lo, hi):
    """od: (T,K,K) raw counts. Returns X (rows, 48+4), y (rows,) for all
    K*K pairs with targets t in [lo,hi)."""
    T, K, _ = od.shape
    tod = np.array([t.hour * 2 + t.minute // 30 for t in ts])
    dow = np.array([t.dayofweek for t in ts])
    tod_sin = np.sin(2 * np.pi * tod / BINS_PER_DAY)
    tod_cos = np.cos(2 * np.pi * tod / BINS_PER_DAY)
    dow_sin = np.sin(2 * np.pi * dow / 7)
    dow_cos = np.cos(2 * np.pi * dow / 7)

    rows_X, rows_y = [], []
    for t in range(max(lo, LOOKBACK), hi):
        lags = od[t - LOOKBACK:t]  # (48, K, K)
        lags_flat = lags.reshape(LOOKBACK, K * K).T  # (K*K, 48)
        ctx = np.array([tod_sin[t], tod_cos[t], dow_sin[t], dow_cos[t]])
        ctx_tiled = np.tile(ctx, (K * K, 1))
        X_t = np.concatenate([lags_flat, ctx_tiled], axis=1)  # (K*K, 52)
        y_t = od[t].reshape(K * K)
        rows_X.append(X_t)
        rows_y.append(y_t)
    return np.vstack(rows_X), np.concatenate(rows_y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flowpath", type=str, default="shanghai_od_zones_k10_30min_1channel.npz")
    ap.add_argument("--max_iter", type=int, default=300)
    ap.add_argument("--max_depth", type=int, default=6)
    ap.add_argument("--learning_rate", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    od = np.load(BASE_DIR / args.flowpath)["arr_0"][0]
    T, K, _ = od.shape
    ts = compressed_timestamps()
    assert len(ts) == T, f"timestamp length {len(ts)} != T {T}"

    X_train, y_train = build_rows(od, ts, 0, TRAIN_END)
    X_val, y_val = build_rows(od, ts, TRAIN_END, VAL_END)
    X_test, y_test = build_rows(od, ts, VAL_END, T)
    print(f"train/val/test rows: {len(X_train)}/{len(X_val)}/{len(X_test)}  (K*K={K*K} pairs pooled per window)")

    y_train_log = np.log1p(y_train)
    model = HistGradientBoostingRegressor(
        max_iter=args.max_iter,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        random_state=args.seed,
        early_stopping=False,
        max_bins=255,
    )
    model.fit(X_train, y_train_log)

    pred_val_log = model.predict(X_val)
    val_mse_log = np.mean((pred_val_log - np.log1p(y_val)) ** 2)
    print(f"val log-space MSE: {val_mse_log:.4f}")

    pred_test_log = model.predict(X_test)
    pred_test = np.expm1(pred_test_log)
    pred_test[pred_test < 0] = 0

    nz = y_test > 1e-5
    mse = np.mean((pred_test[nz] - y_test[nz]) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(pred_test[nz] - y_test[nz]))
    mape = np.mean(np.abs((pred_test[nz] - y_test[nz]) / y_test[nz])) * 100
    r2 = 1 - np.sum((y_test[nz] - pred_test[nz]) ** 2) / np.sum((y_test[nz] - y_test[nz].mean()) ** 2)
    pcc = np.corrcoef(y_test[nz], pred_test[nz])[0, 1]
    metrics = dict(MSE=float(mse), RMSE=float(rmse), MAE=float(mae), MAPE=float(mape), R2=float(r2), PCC=float(pcc))
    print("test metrics:", metrics)

    save_dir = BASE_DIR / "save_od_gbm" / f"k{K}_{datetime.now().strftime('%y%m%d%H%M%S')}"
    save_dir.mkdir(parents=True, exist_ok=True)
    np.save(save_dir / "test_prediction.npy", pred_test)
    np.save(save_dir / "test_groundtruth.npy", y_test)
    with open(save_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(save_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    print("saved ->", save_dir)


if __name__ == "__main__":
    main()
