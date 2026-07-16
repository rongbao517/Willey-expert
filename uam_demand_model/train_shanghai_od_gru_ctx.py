# -*- coding: utf-8 -*-
"""
PairGRU + explicit time-of-day/day-of-week context, concatenated as extra
input channels at every lookback step (simple concat, NOT the ASTT's
FiLM/context-graph machinery -- that added parameters and made ASTT worse;
concatenation is nearly free for this much smaller GRU).
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).parent
GLOBAL_START = pd.Timestamp("2015-04-01 00:00:00")
BINS_PER_DAY = 48
TRAIN_END = 1104
VAL_END = 1248
LOOKBACK = 48


def compressed_timestamps(n_bins_full=1440, missing_start=816, missing_end=864, bin_minutes=30):
    full_ts = [GLOBAL_START + pd.Timedelta(minutes=bin_minutes * b) for b in range(n_bins_full)]
    return [t for b, t in enumerate(full_ts) if not (missing_start <= b < missing_end)]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flowpath", type=str, default="shanghai_od_zones_k10_30min_1channel.npz")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batchsize", type=int, default=64)
    ap.add_argument("--epoch", type=int, default=150)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


class PairGRUCtx(nn.Module):
    def __init__(self, in_dim=5, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(
            in_dim, hidden, num_layers=layers, batch_first=True,
            bidirectional=True, dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):  # x: (B*K*K, T, in_dim)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


def build_windows_ctx(od, ts, lo, hi):
    """od: (T,K,K) raw counts. Returns X:(N,LOOKBACK,K,K,5), y:(N,K,K)."""
    T, K, _ = od.shape
    tod = np.array([t.hour * 2 + t.minute // 30 for t in ts])
    dow = np.array([t.dayofweek for t in ts])
    tod_sin = np.sin(2 * np.pi * tod / BINS_PER_DAY).astype(np.float32)
    tod_cos = np.cos(2 * np.pi * tod / BINS_PER_DAY).astype(np.float32)
    dow_sin = np.sin(2 * np.pi * dow / 7).astype(np.float32)
    dow_cos = np.cos(2 * np.pi * dow / 7).astype(np.float32)

    xs, ys = [], []
    for t in range(max(lo, LOOKBACK), hi):
        demand = od[t - LOOKBACK:t]  # (48, K, K)
        window_ctx = np.stack([
            np.broadcast_to(tod_sin[t - LOOKBACK:t, None, None], (LOOKBACK, K, K)),
            np.broadcast_to(tod_cos[t - LOOKBACK:t, None, None], (LOOKBACK, K, K)),
            np.broadcast_to(dow_sin[t - LOOKBACK:t, None, None], (LOOKBACK, K, K)),
            np.broadcast_to(dow_cos[t - LOOKBACK:t, None, None], (LOOKBACK, K, K)),
        ], axis=-1)  # (48, K, K, 4)
        x_t = np.concatenate([demand[..., None], window_ctx], axis=-1)  # (48,K,K,5)
        xs.append(x_t)
        ys.append(od[t])
    return np.stack(xs), np.stack(ys)


def make_loader(X, y, batchsize, shuffle, seed):
    # X: (N, LOOKBACK, K, K, 5) -- log1p only the demand channel (index 0)
    X = X.copy().astype(np.float32)
    X[..., 0] = np.log1p(X[..., 0])
    y_log = np.log1p(y).astype(np.float32)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y_log))
    gen = torch.Generator(); gen.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batchsize, shuffle=shuffle, generator=gen)


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    loss_sum, n_obs = 0.0, 0
    with torch.set_grad_enabled(train):
        for X, y in loader:
            X = X.to(device)  # (B, T, K, K, 5)
            y = y.to(device)  # (B, K, K)
            b, t, k1, k2, c = X.shape
            X_pair = X.permute(0, 2, 3, 1, 4).reshape(b * k1 * k2, t, c)
            y_pair = y.reshape(b * k1 * k2, 1)
            pred = model(X_pair)
            loss = criterion(pred, y_pair)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            loss_sum += loss.item() * b
            n_obs += b
    return loss_sum / max(n_obs, 1)


def predict(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            b, t, k1, k2, c = X.shape
            X_pair = X.permute(0, 2, 3, 1, 4).reshape(b * k1 * k2, t, c)
            pred = model(X_pair).reshape(b, k1, k2).cpu().numpy()
            preds.append(pred); trues.append(y.numpy())
    return np.concatenate(preds), np.concatenate(trues)


def main():
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    print("device:", device)

    od = np.load(BASE_DIR / args.flowpath)["arr_0"][0]
    T, K, _ = od.shape
    ts = compressed_timestamps()
    assert len(ts) == T

    X_train, y_train = build_windows_ctx(od, ts, 0, TRAIN_END)
    X_val, y_val = build_windows_ctx(od, ts, TRAIN_END, VAL_END)
    X_test, y_test = build_windows_ctx(od, ts, VAL_END, T)
    print(f"train/val/test samples: {len(X_train)}/{len(X_val)}/{len(X_test)}  K*K={K*K}")

    train_loader = make_loader(X_train, y_train, args.batchsize, True, args.seed)
    val_loader = make_loader(X_val, y_val, args.batchsize, False, args.seed)
    test_loader = make_loader(X_test, y_test, args.batchsize, False, args.seed)

    model = PairGRUCtx(in_dim=5, hidden=args.hidden, layers=args.layers, dropout=args.dropout).to(device)
    print("params:", sum(p.numel() for p in model.parameters()))
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    save_dir = BASE_DIR / "save_od_gru_ctx" / f"k{K}_{datetime.now().strftime('%y%m%d%H%M%S')}"
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    best_path = save_dir / "pair_gru_ctx.pt"

    best_val = np.inf; wait = 0; log_lines = []
    for epoch in range(args.epoch):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)
        if val_loss < best_val:
            best_val = val_loss; wait = 0
            torch.save(model.state_dict(), best_path)
        else:
            wait += 1
        line = f"epoch {epoch} time {time.time()-t0:.1f}s train_loss {train_loss:.6f} val_loss {val_loss:.6f}"
        print(line); log_lines.append(line)
        if wait >= args.patience:
            print(f"early stopping at epoch {epoch}")
            break

    with open(save_dir / "train_log.txt", "w") as f:
        f.write("\n".join(log_lines) + "\n")

    model.load_state_dict(torch.load(best_path, map_location=device))
    pred_log, true_log = predict(model, test_loader, device)
    np.save(save_dir / "test_prediction_log.npy", pred_log)
    np.save(save_dir / "test_groundtruth_log.npy", true_log)

    pred = np.expm1(pred_log); pred[pred < 0] = 0
    true = np.expm1(true_log)
    nz = true > 1e-5
    mse = np.mean((pred[nz]-true[nz])**2); rmse = np.sqrt(mse)
    mae = np.mean(np.abs(pred[nz]-true[nz]))
    mape = np.mean(np.abs((pred[nz]-true[nz])/true[nz]))*100
    r2 = 1 - np.sum((true[nz]-pred[nz])**2)/np.sum((true[nz]-true[nz].mean())**2)
    pcc = np.corrcoef(true[nz].flatten(), pred[nz].flatten())[0,1]
    metrics = dict(MSE=float(mse), RMSE=float(rmse), MAE=float(mae), MAPE=float(mape), R2=float(r2), PCC=float(pcc))
    print("test metrics:", metrics)
    with open(save_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("saved ->", save_dir)


if __name__ == "__main__":
    main()
