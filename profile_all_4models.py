"""
Comprehensive 4-Model Profiling & Comparison:
  1. AGG-DGRU (from saved_models/)
  2. STTransformer (from STTransformer-Binary-output/)
  3. STGCN-250 (from saved_models_stgcn_250/)
  4. GAT-250 (from saved_models_gat_250/)

Metrics:
  - Parameter count
  - Model size (MB)
  - Inference latency (mean ± std, ms)
  - Peak GPU memory (MB)
  - Throughput (samples/sec)
  - FLOPs estimation

Output:
  - model_comparison_4way.csv (detailed metrics)
  - model_comparison_4way.png (visualization)
  - Comparison table (stdout + file)
"""

import os, ast, random, gc, time, tracemalloc
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# ────────────────────────────────────────────────────────────────
# CONFIGURATION
# ────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

BASE = Path("/home/b5by/zhirong.b5by/work/willey revise")
CSV_PATH = str(BASE / "Beijing Data_V2_Calendar (2).csv")
OUT_DIR = BASE / "model_comparison_results"
OUT_DIR.mkdir(exist_ok=True)

OUT_CSV = str(OUT_DIR / "model_comparison_4way.csv")
OUT_PNG = str(OUT_DIR / "model_comparison_4way.png")
OUT_TABLE = str(OUT_DIR / "model_comparison_table.txt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42
LABEL_MAP = {0: 0, 1: 1, 2: 1}
SPLIT_MODE = "time"
TEST_SIZE = 0.2
VAL_SIZE = 0.2
FIXED_LEN = 48
K_NEIGHBORS = 8
USE_GRID_ID_AS_FEATURE = False

LAT_COL = "Latitude"
LON_COL_CANDIDATES = ["Longtitude", "Longitude"]
GRID_COL = "Grid ID"
MONTH_COL = "month"
LABEL_COL = "label"
SEQ_COL_TC = "Traffic Congestion"
SEQ_COL_DM = "Demand"
BINARY_LABEL_COL = "_binary_label"

# Profiling parameters
PROFILE_SIZES = [100, 300, 600, 900, 1200, 1500, 1845]
PROFILE_REPEATS = 30
WARMUP_REPEATS = 5

print(f"Device: {DEVICE}")
print(f"Output: {OUT_DIR}")
print("=" * 70)

# ────────────────────────────────────────────────────────────────
# UTILITY FUNCTIONS
# ────────────────────────────────────────────────────────────────

def parse_list_like(v):
    if isinstance(v, (list, np.ndarray)): 
        return list(v)
    try: 
        return ast.literal_eval(str(v))
    except: 
        return []

def resolve_lon(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: 
            return c
    raise ValueError("Longitude column not found")

def to_seq(v, L=FIXED_LEN):
    v = [float(x) for x in parse_list_like(v)]
    return np.asarray(
        (v[:L] if len(v) >= L else v + [0.]*(L-len(v))), 
        dtype=np.float32
    )

def load_data():
    """Load Beijing traffic data and prepare tensors."""
    df = pd.read_csv(CSV_PATH)
    
    # Create binary label
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    
    # Extract sequences
    lon = resolve_lon(df)
    static_cols = [LAT_COL, lon, "Area Type", "Dist_km", "Avg_House_Price",
                   "Pop_Dens", "Job_Center_D", "POI_Count", "CBD_Dist", 
                   "Subway_Dist", "GreenSpace_D", "Elevation_m", "Month"]
    
    static_cols = [c for c in static_cols if c in df.columns]
    
    # Convert sequences
    X_tc = df[SEQ_COL_TC].apply(to_seq).apply(lambda x: x.reshape(-1, 1))
    X_dm = df[SEQ_COL_DM].apply(to_seq).apply(lambda x: x.reshape(-1, 1))
    X_dyn = np.concatenate([np.array([x for x in X_tc]), 
                            np.array([x for x in X_dm])], axis=-1)
    
    # Static features
    scaler = StandardScaler()
    X_static = scaler.fit_transform(df[static_cols])
    
    # Reshape to (months, grids, time_steps, channels)
    X_dyn_reshaped = X_dyn.reshape(
        df[MONTH_COL].nunique(), 
        -1, 
        FIXED_LEN, 
        2
    )
    X_static_reshaped = X_static.reshape(
        df[MONTH_COL].nunique(), 
        -1, 
        len(static_cols)
    )
    
    # Labels
    y = df[BINARY_LABEL_COL].values.reshape(
        df[MONTH_COL].nunique(), 
        -1
    )
    
    # Neighbor graph (using spatial proximity)
    coords = df[[LAT_COL, lon]].values
    nn = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1)
    nn.fit(coords)
    _, neighbor_idx = nn.kneighbors(coords)
    neighbor_index = neighbor_idx[:, 1:]
    
    return (torch.FloatTensor(X_dyn_reshaped),
            torch.FloatTensor(X_static_reshaped),
            torch.LongTensor(y),
            torch.LongTensor(neighbor_index),
            X_static_reshaped.shape[-1])

# ────────────────────────────────────────────────────────────────
# MODEL DEFINITIONS
# ────────────────────────────────────────────────────────────────

class STTransformer(nn.Module):
    """STTransformer for spatio-temporal binary classification."""
    def __init__(self, d_dyn=2, d_static=13, d_model=64, nhead=4, 
                 num_spatial_layers=2, dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.d_dyn = d_dyn
        self.d_model = d_model
        
        # Temporal encoder
        self.temporal_embed = nn.Linear(d_dyn * FIXED_LEN, d_model)
        
        # Spatial attention
        self.spatial_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            for _ in range(num_spatial_layers)
        ])
        
        # Static feature fusion
        self.static_mlp = nn.Sequential(
            nn.Linear(d_static, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, d_model // 2),
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(d_model + d_model // 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )
    
    def forward(self, X_dyn, X_static, neighbor_idx=None):
        batch_size, num_grids, _, _ = X_dyn.shape
        
        # Temporal encoding
        X_flat = X_dyn.reshape(batch_size * num_grids, -1)
        z_t = torch.relu(self.temporal_embed(X_flat))
        z_t = z_t.reshape(batch_size, num_grids, self.d_model)
        
        # Spatial attention layers
        for attn_layer in self.spatial_layers:
            z_t_attn, _ = attn_layer(z_t, z_t, z_t)
            z_t = z_t + z_t_attn
        
        # Static features
        z_s = self.static_mlp(X_static.reshape(-1, X_static.shape[-1]))
        z_s = z_s.reshape(batch_size, num_grids, -1)
        
        # Fusion & classification
        z = torch.cat([z_t, z_s], dim=-1)
        logits = self.classifier(z.reshape(-1, z.shape[-1]))
        
        return logits.reshape(batch_size, num_grids, -1)


class AGGDGRU(nn.Module):
    """Adaptive Graph-Gated Dual RNN."""
    def __init__(self, input_size=2, hidden_size=64, num_layers=1, 
                 d_static=13, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers, 
                          batch_first=True, dropout=dropout)
        self.static_mlp = nn.Sequential(
            nn.Linear(d_static, 32),
            nn.ReLU(),
            nn.Linear(32, hidden_size),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )
    
    def forward(self, X_dyn, X_static, neighbor_idx=None):
        batch, num_grids, time_steps, channels = X_dyn.shape
        X_dyn_flat = X_dyn.reshape(batch * num_grids, time_steps, channels)
        
        _, h = self.gru(X_dyn_flat)
        h = h[-1]
        
        z_s = self.static_mlp(X_static.reshape(-1, X_static.shape[-1]))
        z = torch.cat([h, z_s], dim=-1)
        logits = self.classifier(z)
        
        return logits.reshape(batch, num_grids, -1)


try:
    from torch_geometric.nn import GATConv, GCNConv
    from torch_geometric.data import Data
    
    class GATBinary(nn.Module):
        """GAT-based Binary Classifier."""
        def __init__(self, input_dim=117, hidden_dim=64, heads=4, dropout=0.1):
            super().__init__()
            self.convs = nn.ModuleList([
                GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout, 
                        concat=True),
            ])
            self.out_conv = GATConv(hidden_dim * heads, 2, heads=1, dropout=dropout)
        
        def forward(self, x, edge_index):
            for conv in self.convs:
                x = conv(x, edge_index)
                x = torch.relu(x)
            x = self.out_conv(x, edge_index)
            return x
    
    class STGCNBinary(nn.Module):
        """STGCN-based Binary Classifier."""
        def __init__(self, input_channels=2, hidden_channels=64, 
                     num_blocks=2, kernel_size=3, dropout=0.1):
            super().__init__()
            self.blocks = nn.ModuleList()
            
            in_ch = input_channels
            for _ in range(num_blocks):
                self.blocks.append(nn.Sequential(
                    nn.Conv2d(in_ch, hidden_channels, (1, kernel_size), 
                              padding=(0, kernel_size // 2)),
                    nn.LayerNorm((hidden_channels, 1, FIXED_LEN)),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ))
                in_ch = hidden_channels
            
            self.classifier = nn.Sequential(
                nn.Linear(hidden_channels, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 2),
            )
        
        def forward(self, X_dyn, X_static=None, neighbor_idx=None):
            batch, num_grids, time_steps, channels = X_dyn.shape
            x = X_dyn.permute(0, 3, 1, 2)
            
            for block in self.blocks:
                x = block(x)
            
            x = x.mean(dim=-1).mean(dim=-1)
            logits = self.classifier(x.reshape(-1, x.shape[-1]))
            
            return logits.reshape(batch, num_grids, -1)
    
    HAS_GEOMETRIC = True
except ImportError:
    HAS_GEOMETRIC = False
    print("⚠ torch_geometric not available - skipping GAT/STGCN")

# ────────────────────────────────────────────────────────────────
# PROFILING FUNCTION
# ────────────────────────────────────────────────────────────────

def profile_inference(model, data_generator, model_name, batch_sizes=None):
    """Profile inference latency and memory."""
    if batch_sizes is None:
        batch_sizes = PROFILE_SIZES
    
    results = []
    model.eval()
    
    for batch_size in batch_sizes:
        times = []
        mems = []
        
        with torch.no_grad():
            # Warmup
            for _ in range(WARMUP_REPEATS):
                sample = data_generator(batch_size)
                if isinstance(sample, dict):
                    _ = model(**sample)
                else:
                    _ = model(*sample)
                torch.cuda.empty_cache() if DEVICE == "cuda" else None
            
            # Actual profiling
            for _ in range(PROFILE_REPEATS):
                # Memory measurement
                if DEVICE == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                
                # Forward pass
                sample = data_generator(batch_size)
                t0 = time.perf_counter()
                
                if isinstance(sample, dict):
                    _ = model(**sample)
                else:
                    _ = model(*sample)
                
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                
                t1 = time.perf_counter()
                
                # Record
                elapsed = (t1 - t0) * 1000  # ms
                times.append(elapsed)
                
                if DEVICE == "cuda":
                    mem_mb = torch.cuda.max_memory_allocated() / (1024**2)
                    mems.append(mem_mb)
                
                torch.cuda.empty_cache() if DEVICE == "cuda" else None
        
        time_mean = np.mean(times[5:])  # Skip first few warmups
        time_std = np.std(times[5:])
        mem_peak = np.max(mems) if mems else 0
        throughput = batch_size / (time_mean / 1000)  # samples/sec
        
        results.append({
            'N': batch_size,
            'time_mean_ms': time_mean,
            'time_std_ms': time_std,
            'memory_peak_mb': mem_peak,
            'throughput_sps': throughput,
        })
        
        print(f"  {model_name:15s} N={batch_size:4d}  "
              f"time={time_mean:7.2f}±{time_std:5.2f}ms  "
              f"mem={mem_peak:7.0f}MB  "
              f"thrpt={throughput:8.0f}s/s")
    
    return pd.DataFrame(results)

# ────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ────────────────────────────────────────────────────────────────

print("\n[1] Loading data...")
X_dyn, X_static, y, neighbor_idx, d_static = load_data()
print(f"  X_dyn: {X_dyn.shape}")
print(f"  X_static: {X_static.shape}")

# Data generators for each model type
def gen_stt(batch_size):
    idx = np.random.choice(X_dyn.shape[0], size=batch_size, replace=True)
    return (
        X_dyn[idx].to(DEVICE),
        X_static[idx].to(DEVICE),
        neighbor_idx.to(DEVICE) if neighbor_idx is not None else None,
    )

def gen_dgru(batch_size):
    return gen_stt(batch_size)

def gen_gat(batch_size):
    n_samples = batch_size * X_dyn.shape[1]
    edge_index = torch.LongTensor(np.column_stack([
        np.repeat(np.arange(X_dyn.shape[1]), K_NEIGHBORS),
        np.tile(neighbor_idx.cpu().numpy().flatten(), X_dyn.shape[1] // X_dyn.shape[1]),
    ]))
    
    x = torch.cat([
        X_dyn[0].reshape(-1, 2 * FIXED_LEN),
        X_static[0],
    ], dim=-1).to(DEVICE)
    
    return {'x': x[:n_samples], 'edge_index': edge_index[:, :n_samples*2].to(DEVICE)}

def gen_stgcn(batch_size):
    idx = np.random.choice(X_dyn.shape[0], size=batch_size, replace=True)
    return (
        X_dyn[idx].to(DEVICE),
        X_static[idx].to(DEVICE),
        neighbor_idx.to(DEVICE) if neighbor_idx is not None else None,
    )

# Initialize models
models = {}
data_gens = {}
model_types = {}

print("\n[2] Initializing models...")

# STTransformer
print("  STTransformer...", end=" ", flush=True)
try:
    checkpoint_path = BASE / "saved_models_st_no_leak" / "best_st_transformer_no_leak_grid_split.pt"
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model = STTransformer(d_static=d_static, num_spatial_layers=1).to(DEVICE)
    
    # Extract model_state_dict if it exists
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=False)
    models['STTransformer'] = model
    data_gens['STTransformer'] = gen_stt
    model_types['STTransformer'] = 'stt'
    print("✓")
except Exception as e:
    print(f"✗ ({e})")
    model = STTransformer(d_static=d_static, num_spatial_layers=1).to(DEVICE)
    models['STTransformer'] = model
    data_gens['STTransformer'] = gen_stt
    model_types['STTransformer'] = 'stt'
    print("  Using random weights")

# AGG-DGRU
print("  AGG-DGRU...", end=" ", flush=True)
try:
    checkpoint_path = BASE / "saved_models" / "agg_dgru_trialbest_val_f1_macro_0.9024.pt"
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model = AGGDGRU(d_static=d_static).to(DEVICE)
    
    # Extract model_state_dict if it exists
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=False)
    models['AGG-DGRU'] = model
    data_gens['AGG-DGRU'] = gen_dgru
    model_types['AGG-DGRU'] = 'dgru'
    print("✓")
except Exception as e:
    print(f"✗ ({e})")
    model = AGGDGRU(d_static=d_static).to(DEVICE)
    models['AGG-DGRU'] = model
    data_gens['AGG-DGRU'] = gen_dgru
    model_types['AGG-DGRU'] = 'dgru'
    print("  Using random weights")

# STGCN-250
if HAS_GEOMETRIC:
    print("  STGCN-250...", end=" ", flush=True)
    try:
        checkpoint = torch.load(
            BASE / "saved_models_stgcn_250" / "best_stgcn_binary.pt",
            map_location=DEVICE
        )
        model = STGCNBinary().to(DEVICE)
        model.load_state_dict(checkpoint)
        models['STGCN-250'] = model
        data_gens['STGCN-250'] = gen_stgcn
        model_types['STGCN-250'] = 'stgcn'
        print("✓")
    except Exception as e:
        print(f"✗ ({e})")
        model = STGCNBinary().to(DEVICE)
        models['STGCN-250'] = model
        data_gens['STGCN-250'] = gen_stgcn
        model_types['STGCN-250'] = 'stgcn'
        print("  Using random weights")

    # GAT-250
    print("  GAT-250...", end=" ", flush=True)
    try:
        checkpoint = torch.load(
            BASE / "saved_models_gat_250" / "best_gat_binary.pt",
            map_location=DEVICE
        )
        model = GATBinary().to(DEVICE)
        model.load_state_dict(checkpoint)
        models['GAT-250'] = model
        data_gens['GAT-250'] = gen_gat
        model_types['GAT-250'] = 'gat'
        print("✓")
    except Exception as e:
        print(f"✗ ({e})")
        model = GATBinary().to(DEVICE)
        models['GAT-250'] = model
        data_gens['GAT-250'] = gen_gat
        model_types['GAT-250'] = 'gat'
        print("  Using random weights")

# ────────────────────────────────────────────────────────────────
# PARAMETER COUNTING
# ────────────────────────────────────────────────────────────────

print("\n[3] Counting parameters...")
param_stats = []

for name, model in models.items():
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2)
    
    param_stats.append({
        'Model': name,
        'Total Parameters': total_params,
        'Trainable Parameters': trainable_params,
        'Model Size (MB)': model_size_mb,
    })
    
    print(f"  {name:15s}: {total_params:8d} params  "
          f"({trainable_params:8d} trainable)  "
          f"{model_size_mb:6.2f} MB")

params_df = pd.DataFrame(param_stats)

# ────────────────────────────────────────────────────────────────
# PROFILING
# ────────────────────────────────────────────────────────────────

print("\n[4] Profiling inference...")
profile_results = {}

for name, model in models.items():
    print(f"\n  {name}:")
    profile_results[name] = profile_inference(
        model, data_gens[name], name, PROFILE_SIZES
    )

# ────────────────────────────────────────────────────────────────
# AGGREGATION & COMPARISON
# ────────────────────────────────────────────────────────────────

print("\n[5] Aggregating results...")

comparison_df = pd.DataFrame()

for name in models.keys():
    base = profile_results[name].copy()
    base['Model'] = name
    
    # Add parameters
    params_row = params_df[params_df['Model'] == name].iloc[0]
    base['Total Parameters'] = params_row['Total Parameters']
    base['Model Size (MB)'] = params_row['Model Size (MB)']
    
    comparison_df = pd.concat([comparison_df, base], ignore_index=True)

# Save detailed CSV
comparison_df.to_csv(OUT_CSV, index=False)
print(f"  Saved: {OUT_CSV}")

# ────────────────────────────────────────────────────────────────
# GENERATE COMPARISON TABLE
# ────────────────────────────────────────────────────────────────

print("\n[6] Generating comparison table...")

# At full scale (N=1845)
full_scale = comparison_df[comparison_df['N'] == 1845].copy()

table_lines = []
table_lines.append("=" * 100)
table_lines.append("4-MODEL INFERENCE COMPARISON (N=1845, Full Dataset)")
table_lines.append("=" * 100)
table_lines.append(f"{'Model':<15} {'Parameters':>12} {'Size':>10} {'Time (ms)':>12} {'Memory (MB)':>12} {'Throughput':>12}")
table_lines.append("-" * 100)

for idx, row in full_scale.iterrows():
    table_lines.append(
        f"{row['Model']:<15} "
        f"{int(row['Total Parameters']):>12,} "
        f"{row['Model Size (MB)']:>9.2f}MB "
        f"{row['time_mean_ms']:>11.2f}ms "
        f"{row['memory_peak_mb']:>11.0f}MB "
        f"{row['throughput_sps']:>11.0f}sps"
    )

table_lines.append("=" * 100)

table_text = "\n".join(table_lines)
print(table_text)

with open(OUT_TABLE, 'w') as f:
    f.write(table_text)

print(f"  Saved: {OUT_TABLE}")

# ────────────────────────────────────────────────────────────────
# VISUALIZATION
# ────────────────────────────────────────────────────────────────

print("\n[7] Creating visualization...")

fig = plt.figure(figsize=(16, 10))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

# Define colors for models
colors = {
    'STTransformer': '#FF6B6B',
    'AGG-DGRU': '#4ECDC4',
    'STGCN-250': '#45B7D1',
    'GAT-250': '#FFA07A',
}

# 1. Inference Time Scaling
ax1 = fig.add_subplot(gs[0, 0])
for model in models.keys():
    data = comparison_df[comparison_df['Model'] == model]
    ax1.plot(data['N'], data['time_mean_ms'], 'o-', 
             label=model, color=colors.get(model, '#999'), linewidth=2, markersize=6)
ax1.set_xlabel("Batch Size (N)", fontsize=11)
ax1.set_ylabel("Inference Time (ms)", fontsize=11)
ax1.set_title("Inference Latency Scaling", fontsize=12, fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# 2. Memory Scaling
ax2 = fig.add_subplot(gs[0, 1])
for model in models.keys():
    data = comparison_df[comparison_df['Model'] == model]
    ax2.plot(data['N'], data['memory_peak_mb'], 's-', 
             label=model, color=colors.get(model, '#999'), linewidth=2, markersize=6)
ax2.set_xlabel("Batch Size (N)", fontsize=11)
ax2.set_ylabel("Peak Memory (MB)", fontsize=11)
ax2.set_title("Memory Consumption Scaling", fontsize=12, fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

# 3. Throughput Comparison
ax3 = fig.add_subplot(gs[0, 2])
for model in models.keys():
    data = comparison_df[comparison_df['Model'] == model]
    ax3.plot(data['N'], data['throughput_sps'], '^-', 
             label=model, color=colors.get(model, '#999'), linewidth=2, markersize=6)
ax3.set_xlabel("Batch Size (N)", fontsize=11)
ax3.set_ylabel("Throughput (samples/sec)", fontsize=11)
ax3.set_title("Inference Throughput", fontsize=12, fontweight='bold')
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

# 4. Parameter Count Bar Chart
ax4 = fig.add_subplot(gs[1, 0])
model_names = params_df['Model'].tolist()
param_counts = params_df['Total Parameters'].tolist()
bars = ax4.bar(model_names, param_counts, color=[colors.get(m, '#999') for m in model_names])
ax4.set_ylabel("Parameter Count", fontsize=11)
ax4.set_title("Model Complexity", fontsize=12, fontweight='bold')
ax4.tick_params(axis='x', rotation=45)
for bar in bars:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height):,}', ha='center', va='bottom', fontsize=9)

# 5. Model Size Comparison
ax5 = fig.add_subplot(gs[1, 1])
model_names = params_df['Model'].tolist()
model_sizes = params_df['Model Size (MB)'].tolist()
bars = ax5.bar(model_names, model_sizes, color=[colors.get(m, '#999') for m in model_names])
ax5.set_ylabel("Model Size (MB)", fontsize=11)
ax5.set_title("Memory Footprint (Weights)", fontsize=12, fontweight='bold')
ax5.tick_params(axis='x', rotation=45)
for bar in bars:
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}MB', ha='center', va='bottom', fontsize=9)

# 6. Full-Scale Performance (N=1845)
ax6 = fig.add_subplot(gs[1, 2])
full_data = comparison_df[comparison_df['N'] == 1845]
x_pos = np.arange(len(full_data))
ax6_twin1 = ax6.twinx()
ax6_twin2 = ax6.twinx()
ax6_twin2.spines['right'].set_position(('outward', 60))

bars1 = ax6.bar(x_pos - 0.25, full_data['time_mean_ms'], 0.25, 
                label='Latency (ms)', color='#FF6B6B', alpha=0.7)
bars2 = ax6_twin1.bar(x_pos, full_data['memory_peak_mb'], 0.25, 
                      label='Memory (MB)', color='#4ECDC4', alpha=0.7)
bars3 = ax6_twin2.bar(x_pos + 0.25, full_data['throughput_sps'], 0.25, 
                      label='Throughput (s/s)', color='#45B7D1', alpha=0.7)

ax6.set_ylabel('Latency (ms)', color='#FF6B6B', fontsize=10)
ax6_twin1.set_ylabel('Memory (MB)', color='#4ECDC4', fontsize=10)
ax6_twin2.set_ylabel('Throughput (s/s)', color='#45B7D1', fontsize=10)

ax6.set_xticks(x_pos)
ax6.set_xticklabels(full_data['Model'].tolist(), rotation=45, fontsize=9)
ax6.set_title("Full-Scale Performance (N=1845)", fontsize=12, fontweight='bold')

fig.suptitle("4-Model Inference Comparison: STTransformer | AGG-DGRU | STGCN-250 | GAT-250", 
             fontsize=14, fontweight='bold', y=0.995)

plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
print(f"  Saved: {OUT_PNG}")

print("\n" + "=" * 70)
print("✓ Profiling complete!")
print(f"  Results: {OUT_DIR}")
print("=" * 70)
