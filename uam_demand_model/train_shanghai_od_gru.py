# -*- coding: utf-8 -*-
"""
Shared-weight GRU for K-zone OD demand prediction, adapted from the
per-site SiteGRU (train_shanghai_demand_gru.py, R2=0.799 on the simpler
per-site task) -- same idea, applied to OD pairs instead of single sites.

Motivation: the ASTT graph-attention model (uam_airspace_context_od_v2.py)
plateaus around R2=0.45-0.70 across every K/loss/context variant tried.
It's a much larger, more complex architecture (274k params, weather-context
encoder, multi-head graph attention) built for NYC's full-year, 11-channel
dataset. On our ~1200-sample, channel=1 Shanghai data it likely has more
capacity than the data can support. A small shared-weight GRU (treating
each of the K*K OD pairs as an independent sequence, same weights across
all pairs -- effectively K*K x more training sequences per batch) already
proved far more sample-efficient on the analogous per-site task.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).parent

TRAIN_END = 1104  # compressed days 0-22 (23 days): 04-01..04-24 minus missing 04-18
VAL_END = 1248     # compressed days 23-25 (3 days): 04-25..04-27
# test = compressed days 26-28 (3 days): 04-28..04-30, i.e. [VAL_END, T)
LOOKBACK = 48
HORIZON = 1


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flowpath", type=str, default="shanghai_od_zones_k10_30min_1channel.npz")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batchsize", type=int, default=64)
    ap.add_argument("--epoch", type=int, default=150)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


class PairGRU(nn.Module):
    def __init__(self, in_dim=1, hidden=64, layers=1, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(
            in_dim, hidden, num_layers=layers, batch_first=True,
            bidirectional=True, dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, in_dim),
        )

    def forward(self, x):  # x: (B*K*K, T, C)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


def build_windows(od, lo, hi):
    """od: (T, K, K) raw counts. Windows with target t in [lo,hi), t-LOOKBACK>=0."""
    xs, ys = [], []
    for t in range(max(lo, LOOKBACK), hi):
        xs.append(od[t - LOOKBACK:t])
        ys.append(od[t])
    return np.stack(xs), np.stack(ys)  # (N,T,K,K), (N,K,K)


def make_loader(X, y, batchsize, shuffle, seed):
    X_log = np.log1p(X).astype(np.float32)
    y_log = np.log1p(y).astype(np.float32)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_log), torch.from_numpy(y_log))
    gen = torch.Generator(); gen.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batchsize, shuffle=shuffle, generator=gen)


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    loss_sum, n_obs = 0.0, 0
    with torch.set_grad_enabled(train):
        for X, y in loader:
            X = X.to(device)  # (B, T, K, K)
            y = y.to(device)  # (B, K, K)
            b, t, k1, k2 = X.shape
            X_pair = X.permute(0, 2, 3, 1).reshape(b * k1 * k2, t, 1)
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
            b, t, k1, k2 = X.shape
            X_pair = X.permute(0, 2, 3, 1).reshape(b * k1 * k2, t, 1)
            pred = model(X_pair).reshape(b, k1, k2).cpu().numpy()
            preds.append(pred); trues.append(y.numpy())
    return np.concatenate(preds), np.concatenate(trues)


def main():
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    print("device:", device)

    od = np.load(BASE_DIR / args.flowpath)["arr_0"][0]  # (T, K, K)
    T, K, _ = od.shape
    print(f"od shape {od.shape}")

    X_train, y_train = build_windows(od, 0, TRAIN_END)
    X_val, y_val = build_windows(od, TRAIN_END, VAL_END)
    X_test, y_test = build_windows(od, VAL_END, T)
    print(f"train/val/test samples: {len(X_train)}/{len(X_val)}/{len(X_test)}  (each x K*K={K*K} pairs)")

    train_loader = make_loader(X_train, y_train, args.batchsize, True, args.seed)
    val_loader = make_loader(X_val, y_val, args.batchsize, False, args.seed)
    test_loader = make_loader(X_test, y_test, args.batchsize, False, args.seed)

    model = PairGRU(in_dim=1, hidden=args.hidden, layers=args.layers, dropout=args.dropout).to(device)
    print("params:", sum(p.numel() for p in model.parameters()))
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    save_dir = BASE_DIR / "save_od_gru" / f"k{K}_{datetime.now().strftime('%y%m%d%H%M%S')}"
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    best_path = save_dir / "pair_gru.pt"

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
