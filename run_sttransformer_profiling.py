"""
STTransformer inference profiling — GPU timing + peak memory.

Mirrors the AGG-DGRU profiling in run_agg_dgru_server.py.
Outputs:
  saved_models/stt_inference_profile.csv   (N, inference_time_ms, peak_memory_mb)
  STTransformer-Binary-output/stt_inference_time.png
  STTransformer-Binary-output/stt_peak_memory.png
"""
import ast, os, random, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ── config (must match notebook) ─────────────────────────────────────
CSV_PATH   = "/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv"
SAVE_DIR   = "/home/b5by/zhirong.b5by/work/willey revise/saved_models"
OUT_DIR    = "/home/b5by/zhirong.b5by/work/willey revise/STTransformer-Binary-output"
CKPT_PATH  = str(Path(SAVE_DIR) / "best_st_transformer_binary.pt")

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42
LABEL_MAP   = {0: 0, 1: 1, 2: 1}
FIXED_LEN   = 48
K_NEIGHBORS = 8

LAT_COL             = "Latitude"
LON_COL_CANDIDATES  = ["Longtitude", "Longitude"]
GRID_COL            = "Grid ID"
MONTH_COL           = "month"
LABEL_COL           = "label"
SEQ_COL_TC          = "Traffic Congestion"
SEQ_COL_DM          = "Demand"
BINARY_LABEL_COL    = "_binary_label"

N_VALUES  = [100, 300, 600, 900, 1200, 1500, 1845]
REPEATS   = 30

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


# ── helpers ───────────────────────────────────────────────────────────
def set_seed(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def resolve_lon(df: pd.DataFrame) -> str:
    for c in LON_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError("Longitude column not found")


def parse_list_like(v) -> list:
    if isinstance(v, (list, np.ndarray)):
        return list(v)
    try:
        return ast.literal_eval(str(v))
    except Exception:
        return []


def to_fixed_len(v, L: int = FIXED_LEN) -> np.ndarray:
    v = [float(x) for x in parse_list_like(v)]
    return np.asarray((v[:L] if len(v) >= L else v + [0.0] * (L - len(v))), dtype=np.float32)


def get_static_cols(df: pd.DataFrame) -> list[str]:
    lon = resolve_lon(df)
    cands = [LAT_COL, lon, "Area Type", "Dist_km", "Avg_House_Price",
             "month_sin", "month_cos", "Avg_Temp", "Avg_Wind_km_h",
             "Avg_Humidity_%", "Avg_Visibility_km", "Avg_Cloud_%", "Avg_Shortwave_W_m2"]
    return [c for c in cands if c in df.columns]


def build_adj(grid_info: pd.DataFrame, lon_col: str, k: int) -> np.ndarray:
    N = len(grid_info)
    A = np.zeros((N, N), dtype=np.float32)
    coords = grid_info[[LAT_COL, lon_col]].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, N), metric="euclidean").fit(coords)
    _, neigh = nbrs.kneighbors(coords)
    for i, ns in enumerate(neigh):
        for j in ns[1:]:
            if i != int(j):
                A[i, int(j)] = 1.0
                A[int(j), i] = 1.0
    return A


def build_neighbor_index(A: np.ndarray) -> torch.Tensor:
    N = A.shape[0]
    nl = []
    for i in range(N):
        ns = np.where(A[i] > 0)[0].astype(int).tolist()
        nl.append([i] + [j for j in ns if j != i])
    max_deg = max(len(x) for x in nl)
    idx = np.full((N, max_deg), -1, dtype=np.int64)
    for i, ns in enumerate(nl):
        idx[i, : len(ns)] = ns
    return torch.tensor(idx, dtype=torch.long)


# ── model ─────────────────────────────────────────────────────────────
class LocalSpatialAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.2):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, neighbor_index):
        B, N, D = x.shape
        K = neighbor_index.shape[1]
        q = self.q_proj(x).view(B, N, self.nhead, self.head_dim)
        k = self.k_proj(x).view(B, N, self.nhead, self.head_dim)
        v = self.v_proj(x).view(B, N, self.nhead, self.head_dim)
        valid = neighbor_index >= 0
        safe  = neighbor_index.clamp(min=0)
        k_n = k[:, safe]; v_n = v[:, safe]
        scores = (q.unsqueeze(2) * k_n).sum(-1) * self.scale
        scores = scores.masked_fill(~valid.view(1, N, K, 1), -1e9)
        attn = torch.softmax(scores, dim=2)
        attn = self.dropout(attn)
        out = (attn.unsqueeze(-1) * v_n).sum(2).reshape(B, N, D)
        return self.out_proj(out)


class LocalSpatialTransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 128, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = LocalSpatialAttention(d_model, nhead, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model))
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, neighbor_index):
        x = x + self.drop1(self.attn(self.norm1(x), neighbor_index))
        return x + self.drop2(self.ffn(self.norm2(x)))


class STTransformerBinaryClassifier(nn.Module):
    def __init__(self, num_nodes, dynamic_channels, static_dim, max_len=48,
                 d_model=64, nhead=4, num_temporal_layers=1, num_spatial_layers=2,
                 dim_feedforward=128, dropout=0.2, num_classes=2):
        super().__init__()
        self.num_nodes = num_nodes
        self.max_len   = max_len
        self.d_model   = d_model
        self.dynamic_proj    = nn.Linear(dynamic_channels, d_model)
        self.static_proj     = nn.Linear(static_dim, d_model)
        self.time_embedding  = nn.Parameter(torch.randn(1, 1, max_len, d_model) * 0.02)
        self.node_embedding  = nn.Parameter(torch.randn(1, num_nodes, 1, d_model) * 0.02)
        self.input_norm      = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu")
        self.temporal_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_temporal_layers)
        self.spatial_blocks   = nn.ModuleList([
            LocalSpatialTransformerBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x_dyn, x_static, neighbor_index):
        B, N, T, _ = x_dyn.shape
        x = self.dynamic_proj(x_dyn) + self.static_proj(x_static).unsqueeze(2)
        x = x + self.time_embedding[:, :, :T, :] + self.node_embedding[:, :N, :, :]
        x = self.input_norm(x).reshape(B * N, T, self.d_model)
        x = self.temporal_encoder(x)
        node_repr = x.mean(1).reshape(B, N, self.d_model)
        for blk in self.spatial_blocks:
            node_repr = blk(node_repr, neighbor_index)
        return self.classifier(node_repr)


# ── data loading ──────────────────────────────────────────────────────
def load_data():
    print("Loading data …")
    df = pd.read_csv(CSV_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    lon_col = resolve_lon(df)
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    if df.duplicated([GRID_COL, MONTH_COL]).any():
        df = df.drop_duplicates([GRID_COL, MONTH_COL], keep="first").reset_index(drop=True)

    static_cols = get_static_cols(df)
    static_raw  = (df[static_cols].apply(pd.to_numeric, errors="coerce")
                   .replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32))

    months = sorted(df[MONTH_COL].dropna().unique().tolist())
    n_test = max(1, int(np.ceil(len(months) * 0.2)))
    n_val  = max(1, int(np.ceil(len(months) * 0.2)))
    train_months = set(months[:-(n_test + n_val)])
    train_idx = df.index[df[MONTH_COL].isin(train_months)].to_numpy()

    scaler     = StandardScaler().fit(static_raw[train_idx])
    static_sc  = scaler.transform(static_raw).astype(np.float32)

    tc = np.stack([to_fixed_len(x) for x in df[SEQ_COL_TC]])
    dm = np.stack([to_fixed_len(x) for x in df[SEQ_COL_DM]])
    tc = StandardScaler().fit(tc[train_idx].reshape(-1, 1)).transform(tc.reshape(-1, 1)).reshape(tc.shape).astype(np.float32)
    dm = StandardScaler().fit(dm[train_idx].reshape(-1, 1)).transform(dm.reshape(-1, 1)).reshape(dm.shape).astype(np.float32)

    grid_info = (df[[GRID_COL, LAT_COL, lon_col]].drop_duplicates(GRID_COL)
                 .sort_values(GRID_COL).reset_index(drop=True))
    grid_ids     = grid_info[GRID_COL].tolist()
    month_to_idx = {m: i for i, m in enumerate(months)}
    grid_to_idx  = {g: i for i, g in enumerate(grid_ids)}

    M = len(months); N = len(grid_ids); D = static_sc.shape[1]; T = FIXED_LEN
    X_dyn    = np.zeros((M, N, T, 2), dtype=np.float32)
    X_static = np.zeros((M, N, D),    dtype=np.float32)

    print(f"Building panel: {M} months × {N} grids …")
    for ri, row in df.iterrows():
        mi = month_to_idx[row[MONTH_COL]]; ni = grid_to_idx[row[GRID_COL]]
        X_dyn[mi, ni, :, 0] = tc[ri]
        X_dyn[mi, ni, :, 1] = dm[ri]
        X_static[mi, ni]    = static_sc[ri]

    A  = build_adj(grid_info, lon_col, K_NEIGHBORS)
    nb = build_neighbor_index(A)

    X_dyn_t    = torch.tensor(X_dyn).to(DEVICE)
    X_static_t = torch.tensor(X_static).to(DEVICE)
    nb_t       = nb.to(DEVICE)
    print(f"X_dyn {tuple(X_dyn_t.shape)}  X_static {tuple(X_static_t.shape)}  neighbor_index {tuple(nb_t.shape)}")
    return X_dyn_t, X_static_t, nb_t, N, D


# ── profiling ─────────────────────────────────────────────────────────
@torch.no_grad()
def profile_inference(model, X_dyn, X_static, nb, n_values=None, repeats=30):
    model.eval()
    use_cuda = X_dyn.device.type == "cuda"
    if n_values is None:
        n_values = N_VALUES
    rows = []
    for N_eff in n_values:
        N_eff = min(int(N_eff), X_dyn.shape[1])
        x_d = X_dyn[:, :N_eff, :, :]
        x_s = X_static[:, :N_eff, :]
        nb_sub = nb[:N_eff, :].clone()
        nb_sub = torch.where(nb_sub < N_eff, nb_sub, torch.full_like(nb_sub, -1))

        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        _ = model(x_d, x_s, nb_sub)  # warm-up

        if use_cuda:
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end   = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                _ = model(x_d, x_s, nb_sub)
            end.record()
            torch.cuda.synchronize()
            elapsed_ms  = start.elapsed_time(end) / repeats
            peak_mem_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
        else:
            t0 = time.perf_counter()
            for _ in range(repeats):
                _ = model(x_d, x_s, nb_sub)
            elapsed_ms  = (time.perf_counter() - t0) * 1000.0 / repeats
            peak_mem_mb = np.nan

        rows.append({"N": N_eff, "inference_time_ms": elapsed_ms, "peak_memory_mb": peak_mem_mb})
        tag = f"N={N_eff:4d}  {elapsed_ms:7.2f} ms"
        if use_cuda:
            tag += f"  {peak_mem_mb:.1f} MB"
        print(tag, flush=True)

    return pd.DataFrame(rows)


# ── main ──────────────────────────────────────────────────────────────
def main():
    set_seed(RANDOM_SEED)
    print(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    X_dyn, X_static, nb, N, D = load_data()

    model = STTransformerBinaryClassifier(
        num_nodes=N, dynamic_channels=2, static_dim=D,
        max_len=FIXED_LEN, d_model=64, nhead=4,
        num_temporal_layers=1, num_spatial_layers=2,
        dim_feedforward=128, dropout=0.0,
    ).to(DEVICE)

    ckpt = Path(CKPT_PATH)
    if ckpt.exists():
        state = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        sd = state.get("model_state_dict", state)
        model.load_state_dict(sd)
        print(f"Loaded checkpoint: {ckpt}")
    else:
        print(f"No checkpoint at {ckpt} — using random weights (timing unaffected)")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    print(f"\nProfiling inference (repeats={REPEATS}) …")
    df = profile_inference(model, X_dyn, X_static, nb, n_values=N_VALUES, repeats=REPEATS)

    csv_out = Path(SAVE_DIR) / "stt_inference_profile.csv"
    df.to_csv(csv_out, index=False)
    print(f"\nSaved: {csv_out}")
    print(df.to_string(index=False))

    # ── plots ──────────────────────────────────────────────────────────
    plt.figure(figsize=(7, 4))
    plt.plot(df["N"], df["inference_time_ms"], marker="o")
    plt.xlabel("Number of grid nodes N")
    plt.ylabel("Inference time per run (ms)")
    plt.title("STTransformer inference time vs grid nodes")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(str(Path(OUT_DIR) / "stt_inference_time.png"), dpi=150)
    plt.close()

    if df["peak_memory_mb"].notna().any():
        plt.figure(figsize=(7, 4))
        plt.plot(df["N"], df["peak_memory_mb"], marker="o", color="orange")
        plt.xlabel("Number of grid nodes N")
        plt.ylabel("Peak GPU memory (MB)")
        plt.title("STTransformer peak GPU memory vs grid nodes")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(str(Path(OUT_DIR) / "stt_peak_memory.png"), dpi=150)
        plt.close()

    print("Done.")


if __name__ == "__main__":
    main()
