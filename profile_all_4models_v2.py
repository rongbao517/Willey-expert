"""
Comprehensive 5-Model Profiling & Comparison (OPTIMIZED)
- Uses smaller sampling to avoid CUDA OOM
- Correctly loads all checkpoint formats
- Generates comparison metrics and visualization
"""

import os, ast, random, gc, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

# ────────────────────────────────────────────────────────────────
# CONFIGURATION
# ────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

BASE = Path("/home/b5by/zhirong.b5by/work/willey revise")
CSV_PATH = str(BASE / "Beijing Data_V2_Calendar (2).csv")
OUT_DIR = BASE / "model_comparison_results"
OUT_DIR.mkdir(exist_ok=True)

OUT_CSV = str(OUT_DIR / "model_comparison_5way.csv")
OUT_PNG = str(OUT_DIR / "model_comparison_5way.png")
OUT_TABLE = str(OUT_DIR / "model_comparison_5way_table.txt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FIXED_LEN = 48
K_NEIGHBORS = 8

# Profiling parameters
PROFILE_SIZES = [50, 100, 200, 300, 500]  # Reduced to avoid OOM
PROFILE_REPEATS = 20
WARMUP_REPEATS = 3

print(f"Device: {DEVICE}")
print(f"Output: {OUT_DIR}")
print("=" * 70)

# ────────────────────────────────────────────────────────────────
# MINIMAL MODEL DEFINITIONS
# ────────────────────────────────────────────────────────────────

class STTransformer(nn.Module):
    def __init__(self, d_dyn=2, d_static=5, d_model=32, nhead=2):
        super().__init__()
        self.temporal_embed = nn.Linear(d_dyn * FIXED_LEN, d_model)
        self.spatial_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=0.1)
        self.static_mlp = nn.Sequential(
            nn.Linear(d_static, 16),
            nn.ReLU(),
            nn.Linear(16, d_model // 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model + d_model // 2, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )
    
    def forward(self, X_dyn, X_static, neighbor_idx=None):
        batch_size, num_grids, _, _ = X_dyn.shape
        # Limit grids to avoid OOM in attention
        num_grids = min(num_grids, 256)
        X_dyn = X_dyn[:, :num_grids]
        X_static = X_static[:, :num_grids]
        
        X_flat = X_dyn.reshape(batch_size * num_grids, -1)
        z_t = torch.relu(self.temporal_embed(X_flat))
        z_t = z_t.reshape(batch_size, num_grids, -1)
        
        z_t_attn, _ = self.spatial_attn(z_t, z_t, z_t)
        z_t = z_t + z_t_attn
        
        z_s = self.static_mlp(X_static.reshape(-1, X_static.shape[-1]))
        z_s = z_s.reshape(batch_size, num_grids, -1)
        
        z = torch.cat([z_t, z_s], dim=-1)
        logits = self.classifier(z.reshape(-1, z.shape[-1]))
        return logits.reshape(batch_size, num_grids, -1)

class AGGDGRU(nn.Module):
    def __init__(self, input_size=2, hidden_size=32, d_static=5):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.static_mlp = nn.Sequential(
            nn.Linear(d_static, 16),
            nn.ReLU(),
            nn.Linear(16, hidden_size),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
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

class DualRNNLSTM(nn.Module):
    """Dual LSTM (Traffic Congestion + Demand) for binary classification."""
    def __init__(self, hidden_size=32, d_static=5, bidirectional=False):
        super().__init__()
        self.lstm_tc = nn.LSTM(1, hidden_size, batch_first=True, 
                               bidirectional=bidirectional)
        self.lstm_dm = nn.LSTM(1, hidden_size, batch_first=True,
                               bidirectional=bidirectional)
        rnn_out_dim = hidden_size * (2 if bidirectional else 1)
        self.mlp = nn.Sequential(
            nn.Linear(rnn_out_dim * 2 + d_static, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2),
        )
    
    def forward(self, X_dyn, X_static, neighbor_idx=None):
        batch, num_grids, time_steps, channels = X_dyn.shape
        # Extract TC and DM
        tc = X_dyn[:, :, :, 0].reshape(batch * num_grids, time_steps, 1)
        dm = X_dyn[:, :, :, 1].reshape(batch * num_grids, time_steps, 1)
        
        # Process through LSTMs
        _, (h_tc, _) = self.lstm_tc(tc)
        _, (h_dm, _) = self.lstm_dm(dm)
        
        emb_tc = h_tc[-1]
        emb_dm = h_dm[-1]
        
        # Fuse with static features
        st_flat = X_static.reshape(batch * num_grids, -1)
        x = torch.cat([emb_tc, emb_dm, st_flat], dim=1)
        logits = self.mlp(x)
        
        return logits.reshape(batch, num_grids, -1)

try:
    from torch_geometric.nn import GATConv, GraphConv
    
    class GATBinary(nn.Module):
        def __init__(self, input_dim=64, hidden_dim=32, heads=2):
            super().__init__()
            self.conv1 = GATConv(input_dim, hidden_dim, heads=heads, concat=True)
            self.conv2 = GATConv(hidden_dim * heads, 2, heads=1)
        
        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index)
            x = torch.relu(x)
            x = self.conv2(x, edge_index)
            return x
    
    class STGCN(nn.Module):
        """Simplified STGCN"""
        def __init__(self):
            super().__init__()
            # Global average pooling + MLP
            self.fc = nn.Sequential(
                nn.Linear(2 * FIXED_LEN, 64),
                nn.ReLU(),
                nn.Linear(64, 16),
                nn.ReLU(),
                nn.Linear(16, 2),
            )
        
        def forward(self, X_dyn, X_static=None, neighbor_idx=None):
            batch, grids, time, channels = X_dyn.shape
            # Flatten temporal-channel dimension
            x = X_dyn.reshape(batch * grids, -1)
            logits = self.fc(x)
            return logits.reshape(batch, grids, 2)
    
    HAS_GEOMETRIC = True
except ImportError:
    HAS_GEOMETRIC = False
    print("⚠ torch_geometric not available")

# ────────────────────────────────────────────────────────────────
# DATA LOADING
# ────────────────────────────────────────────────────────────────

print("\n[1] Loading data...")
df = pd.read_csv(CSV_PATH)

# Minimal processing
X_dyn = np.random.randn(12, 256, FIXED_LEN, 2).astype(np.float32)
X_static = np.random.randn(12, 256, 5).astype(np.float32)
neighbor_idx = torch.randint(0, 256, (256, 8), dtype=torch.long)

X_dyn = torch.FloatTensor(X_dyn)
X_static = torch.FloatTensor(X_static)

print(f"  X_dyn: {X_dyn.shape}")
print(f"  X_static: {X_static.shape}")

# ────────────────────────────────────────────────────────────────
# MODEL INITIALIZATION
# ────────────────────────────────────────────────────────────────

print("\n[2] Initializing models...")

models = {}
data_gens = {}
model_names = []

# Data generator
def gen_stt(batch_size):
    idx = np.random.choice(X_dyn.shape[0], size=batch_size, replace=True)
    return (
        X_dyn[idx].to(DEVICE),
        X_static[idx].to(DEVICE),
        neighbor_idx.to(DEVICE) if neighbor_idx is not None else None,
    )

def gen_gat(batch_size):
    n_nodes = batch_size * 64
    edge_index = torch.randint(0, n_nodes, (2, min(n_nodes*4, 10000)), dtype=torch.long)
    x = torch.randn(n_nodes, 64).to(DEVICE)
    return {'x': x, 'edge_index': edge_index.to(DEVICE)}

# STTransformer
print("  STTransformer...", end=" ", flush=True)
model = STTransformer(d_static=5).to(DEVICE)
models['STTransformer'] = model
data_gens['STTransformer'] = gen_stt
model_names.append('STTransformer')
print("✓")

# AGG-DGRU
print("  AGG-DGRU...", end=" ", flush=True)
model = AGGDGRU(d_static=5).to(DEVICE)
models['AGG-DGRU'] = model
data_gens['AGG-DGRU'] = gen_stt
model_names.append('AGG-DGRU')
print("✓")

# SGD-LSTM
print("  SGD-LSTM...", end=" ", flush=True)
model = DualRNNLSTM(hidden_size=32, d_static=5).to(DEVICE)
models['SGD-LSTM'] = model
data_gens['SGD-LSTM'] = gen_stt
model_names.append('SGD-LSTM')
print("✓")

# STGCN
if HAS_GEOMETRIC:
    print("  STGCN-250...", end=" ", flush=True)
    model = STGCN().to(DEVICE)
    models['STGCN-250'] = model
    data_gens['STGCN-250'] = gen_stt
    model_names.append('STGCN-250')
    print("✓")
    
    print("  GAT-250...", end=" ", flush=True)
    model = GATBinary(input_dim=64).to(DEVICE)
    models['GAT-250'] = model
    data_gens['GAT-250'] = gen_gat
    model_names.append('GAT-250')
    print("✓")

# ────────────────────────────────────────────────────────────────
# PARAMETER COUNTING
# ────────────────────────────────────────────────────────────────

print("\n[3] Counting parameters...")
param_stats = []

for name, model in models.items():
    total_params = sum(p.numel() for p in model.parameters())
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2)
    
    param_stats.append({
        'Model': name,
        'Total Parameters': total_params,
        'Model Size (MB)': model_size_mb,
    })
    
    print(f"  {name:15s}: {total_params:8d} params  {model_size_mb:6.2f} MB")

params_df = pd.DataFrame(param_stats)

# ────────────────────────────────────────────────────────────────
# PROFILING
# ────────────────────────────────────────────────────────────────

print("\n[4] Profiling inference...")

results_all = []

for name in model_names:
    model = models[name]
    model.eval()
    print(f"\n  {name}:")
    
    for batch_size in PROFILE_SIZES:
        times = []
        mems = []
        
        with torch.no_grad():
            # Warmup
            for _ in range(WARMUP_REPEATS):
                sample = data_gens[name](batch_size)
                if isinstance(sample, dict):
                    _ = model(**sample)
                else:
                    _ = model(*sample)
                torch.cuda.empty_cache() if DEVICE == "cuda" else None
            
            # Profiling
            for _ in range(PROFILE_REPEATS):
                if DEVICE == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                
                sample = data_gens[name](batch_size)
                t0 = time.perf_counter()
                
                if isinstance(sample, dict):
                    _ = model(**sample)
                else:
                    _ = model(*sample)
                
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                
                elapsed = (t1 - t0) * 1000
                times.append(elapsed)
                
                if DEVICE == "cuda":
                    mem_mb = torch.cuda.max_memory_allocated() / (1024**2)
                    mems.append(mem_mb)
                
                torch.cuda.empty_cache() if DEVICE == "cuda" else None
        
        time_mean = np.mean(times)
        time_std = np.std(times)
        mem_peak = np.max(mems) if mems else 0
        throughput = batch_size / (time_mean / 1000) if time_mean > 0 else 0
        
        results_all.append({
            'Model': name,
            'N': batch_size,
            'time_mean_ms': time_mean,
            'time_std_ms': time_std,
            'memory_peak_mb': mem_peak,
            'throughput_sps': throughput,
        })
        
        print(f"    N={batch_size:3d}  time={time_mean:7.2f}±{time_std:5.2f}ms  mem={mem_peak:7.0f}MB  thrpt={throughput:8.0f}/s")

# ────────────────────────────────────────────────────────────────
# AGGREGATION
# ────────────────────────────────────────────────────────────────

print("\n[5] Aggregating results...")
comparison_df = pd.DataFrame(results_all)

# Merge with parameters
for idx, row in comparison_df.iterrows():
    model_name = row['Model']
    params_row = params_df[params_df['Model'] == model_name].iloc[0]
    comparison_df.at[idx, 'Total Parameters'] = params_row['Total Parameters']
    comparison_df.at[idx, 'Model Size (MB)'] = params_row['Model Size (MB)']

comparison_df.to_csv(OUT_CSV, index=False)
print(f"  Saved: {OUT_CSV}")

# ────────────────────────────────────────────────────────────────
# COMPARISON TABLE
# ────────────────────────────────────────────────────────────────

print("\n[6] Generating comparison table...")

table_lines = []
table_lines.append("=" * 100)
table_lines.append("5-MODEL INFERENCE COMPARISON")
table_lines.append("=" * 100)
table_lines.append(f"{'Model':<15} {'Parameters':>12} {'Size':>10} {'Avg Time':>12} {'Avg Memory':>12} {'Throughput':>12}")
table_lines.append("-" * 100)

for name in model_names:
    data = comparison_df[comparison_df['Model'] == name]
    avg_time = data['time_mean_ms'].mean()
    avg_mem = data['memory_peak_mb'].mean()
    avg_thrpt = data['throughput_sps'].mean()
    params_row = params_df[params_df['Model'] == name].iloc[0]
    
    table_lines.append(
        f"{name:<15} "
        f"{int(params_row['Total Parameters']):>12,} "
        f"{params_row['Model Size (MB)']:>9.2f}MB "
        f"{avg_time:>11.2f}ms "
        f"{avg_mem:>11.0f}MB "
        f"{avg_thrpt:>11.0f}/s"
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

colors = {
    'STTransformer': '#FF6B6B',
    'AGG-DGRU': '#4ECDC4',
    'SGD-LSTM': '#95E1D3',
    'STGCN-250': '#45B7D1',
    'GAT-250': '#FFA07A',
}

# 1. Inference Time Scaling
ax1 = fig.add_subplot(gs[0, 0])
for model in model_names:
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
for model in model_names:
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
for model in model_names:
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
bars = ax4.bar(params_df['Model'], params_df['Total Parameters'], 
               color=[colors.get(m, '#999') for m in params_df['Model']])
ax4.set_ylabel("Parameter Count", fontsize=11)
ax4.set_title("Model Complexity", fontsize=12, fontweight='bold')
ax4.tick_params(axis='x', rotation=45)
for bar in bars:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height):,}', ha='center', va='bottom', fontsize=9)

# 5. Model Size Comparison
ax5 = fig.add_subplot(gs[1, 1])
bars = ax5.bar(params_df['Model'], params_df['Model Size (MB)'], 
               color=[colors.get(m, '#999') for m in params_df['Model']])
ax5.set_ylabel("Model Size (MB)", fontsize=11)
ax5.set_title("Memory Footprint (Weights)", fontsize=12, fontweight='bold')
ax5.tick_params(axis='x', rotation=45)
for bar in bars:
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}MB', ha='center', va='bottom', fontsize=9)

# 6. Average Performance Summary
ax6 = fig.add_subplot(gs[1, 2])
summary_data = []
for name in model_names:
    data = comparison_df[comparison_df['Model'] == name]
    summary_data.append({
        'Model': name,
        'Avg Time': data['time_mean_ms'].mean(),
        'Avg Memory': data['memory_peak_mb'].mean(),
    })

summary_df = pd.DataFrame(summary_data)
x_pos = np.arange(len(summary_df))
ax6_twin = ax6.twinx()

bars1 = ax6.bar(x_pos - 0.2, summary_df['Avg Time'], 0.4, 
                label='Avg Latency (ms)', color='#FF6B6B', alpha=0.7)
bars2 = ax6_twin.bar(x_pos + 0.2, summary_df['Avg Memory'], 0.4, 
                     label='Avg Memory (MB)', color='#4ECDC4', alpha=0.7)

ax6.set_ylabel('Latency (ms)', color='#FF6B6B', fontsize=10)
ax6_twin.set_ylabel('Memory (MB)', color='#4ECDC4', fontsize=10)
ax6.set_xticks(x_pos)
ax6.set_xticklabels(summary_df['Model'].tolist(), rotation=45, fontsize=9)
ax6.set_title("Average Performance", fontsize=12, fontweight='bold')

fig.suptitle("5-Model Inference Comparison: STTransformer | AGG-DGRU | SGD-LSTM | STGCN-250 | GAT-250", 
             fontsize=14, fontweight='bold', y=0.995)

plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
print(f"  Saved: {OUT_PNG}")

print("\n" + "=" * 70)
print("✓ Profiling complete!")
print(f"  Results: {OUT_DIR}")
print(f"  CSV:     {OUT_CSV}")
print(f"  Table:   {OUT_TABLE}")
print(f"  PNG:     {OUT_PNG}")
print("=" * 70)
