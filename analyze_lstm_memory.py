#!/usr/bin/env python3
"""
分析 SGD-LSTM 内存占用高的原因
"""
import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 配置
BATCH_SIZES = [50, 100, 200, 300, 500]
NUM_GRIDS = 256
TIME_STEPS = 48
D_STATIC = 5
HIDDEN_SIZE = 32

print("="*80, flush=True)
print("SGD-LSTM 内存占用分析", flush=True)
print("="*80, flush=True)

# ============================================================================
# 1. 生成测试数据
# ============================================================================
print("\n[1] 测试数据维度:", flush=True)
for batch_size in BATCH_SIZES:
    X_dyn = torch.randn(batch_size, NUM_GRIDS, TIME_STEPS, 2, device=device)
    X_static = torch.randn(batch_size, NUM_GRIDS, D_STATIC, device=device)
    mem_mb = (X_dyn.numel() * 4 + X_static.numel() * 4) / 1024 / 1024
    print(f"  N={batch_size:3d}: X_dyn {tuple(X_dyn.shape)}, X_static {tuple(X_static.shape)} → {mem_mb:.1f}MB")

# ============================================================================
# 2. 单个 LSTM 单元的内存占用
# ============================================================================
print("\n[2] LSTM 内存成分分析 (单个 LSTM 单元):")

class SimpleLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, HIDDEN_SIZE, batch_first=True)
    
    def forward(self, x):
        return self.lstm(x)

lstm_model = SimpleLSTM().to(device)

for batch_size in [50, 100, 200, 300, 500]:
    x = torch.randn(batch_size * NUM_GRIDS, TIME_STEPS, 1, device=device)
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    with torch.no_grad():
        _ = lstm_model(x)
    
    peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024
    input_mem = x.numel() * 4 / 1024 / 1024
    output_mem = (batch_size * NUM_GRIDS * HIDDEN_SIZE) * 4 / 1024 / 1024
    
    print(f"  N={batch_size:3d}: 输入 {input_mem:6.1f}MB + 模型缓存 → 峰值 {peak_mem:7.1f}MB " +
          f"(缓存比 {peak_mem/input_mem:.1f}x)")

# ============================================================================
# 3. Dual LSTM (两个 LSTM)
# ============================================================================
print("\n[3] Dual LSTM (两个 LSTM):")

class DualLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm_tc = nn.LSTM(1, HIDDEN_SIZE, batch_first=True)
        self.lstm_dm = nn.LSTM(1, HIDDEN_SIZE, batch_first=True)
    
    def forward(self, tc, dm):
        _, (h_tc, _) = self.lstm_tc(tc)
        _, (h_dm, _) = self.lstm_dm(dm)
        return h_tc[-1], h_dm[-1]

dual_lstm = DualLSTM().to(device)

for batch_size in [50, 100, 200, 300, 500]:
    tc = torch.randn(batch_size * NUM_GRIDS, TIME_STEPS, 1, device=device)
    dm = torch.randn(batch_size * NUM_GRIDS, TIME_STEPS, 1, device=device)
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    with torch.no_grad():
        _ = dual_lstm(tc, dm)
    
    peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024
    input_mem = (tc.numel() + dm.numel()) * 4 / 1024 / 1024
    
    print(f"  N={batch_size:3d}: 输入 {input_mem:6.1f}MB + 双LSTM缓存 → 峰值 {peak_mem:7.1f}MB " +
          f"(缓存比 {peak_mem/input_mem:.1f}x)")

# ============================================================================
# 4. 完整 DualRNNLSTM 模型
# ============================================================================
print("\n[4] 完整 DualRNNLSTM 模型:")

class DualRNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm_tc = nn.LSTM(1, HIDDEN_SIZE, batch_first=True)
        self.lstm_dm = nn.LSTM(1, HIDDEN_SIZE, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(HIDDEN_SIZE * 2 + D_STATIC, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2),
        )
    
    def forward(self, X_dyn, X_static):
        batch, num_grids, time_steps, channels = X_dyn.shape
        tc = X_dyn[:, :, :, 0].reshape(batch * num_grids, time_steps, 1)
        dm = X_dyn[:, :, :, 1].reshape(batch * num_grids, time_steps, 1)
        
        _, (h_tc, _) = self.lstm_tc(tc)
        _, (h_dm, _) = self.lstm_dm(dm)
        
        emb_tc = h_tc[-1]
        emb_dm = h_dm[-1]
        st_flat = X_static.reshape(batch * num_grids, -1)
        
        x = torch.cat([emb_tc, emb_dm, st_flat], dim=1)
        logits = self.mlp(x)
        return logits.reshape(batch, num_grids, -1)

model = DualRNNLSTM().to(device)

for batch_size in [50, 100, 200, 300, 500]:
    X_dyn = torch.randn(batch_size, NUM_GRIDS, TIME_STEPS, 2, device=device)
    X_static = torch.randn(batch_size, NUM_GRIDS, D_STATIC, device=device)
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    with torch.no_grad():
        _ = model(X_dyn, X_static)
    
    peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024
    input_mem = (X_dyn.numel() + X_static.numel()) * 4 / 1024 / 1024
    total_elements = batch_size * NUM_GRIDS * TIME_STEPS * 2
    
    print(f"  N={batch_size:3d}: 输入 {input_mem:6.1f}MB → 峰值 {peak_mem:7.1f}MB " +
          f"(缓存比 {peak_mem/input_mem:.1f}x, 总元素 {total_elements/1e6:.1f}M)")

# ============================================================================
# 5. 内存分解: 激活值 vs 参数
# ============================================================================
print("\n[5] 内存成分分解 (N=500):")

batch_size = 500
X_dyn = torch.randn(batch_size, NUM_GRIDS, TIME_STEPS, 2, device=device)
X_static = torch.randn(batch_size, NUM_GRIDS, D_STATIC, device=device)

# 参数内存
param_mem = sum(p.numel() * 4 for p in model.parameters()) / 1024 / 1024
print(f"  模型参数: {param_mem:.2f} MB")

# 输入数据
input_mem = (X_dyn.numel() + X_static.numel()) * 4 / 1024 / 1024
print(f"  输入数据: {input_mem:.2f} MB")

# 激活值内存估算
activations_mem = 0

# Reshaped 数据
activations_mem += (batch_size * NUM_GRIDS * TIME_STEPS) * 4 / 1024 / 1024  # tc, dm

# LSTM 输出和隐藏状态
# 每个 LSTM: 输出 (batch*grid, time_steps, hidden_size) + 隐藏状态
activations_mem += 2 * (batch_size * NUM_GRIDS * TIME_STEPS * HIDDEN_SIZE) * 4 / 1024 / 1024  # LSTM 输出
activations_mem += 2 * 2 * (batch_size * NUM_GRIDS * HIDDEN_SIZE) * 4 / 1024 / 1024  # h, c for 2 LSTMs

# MLP 中间激活值
activations_mem += 2 * (batch_size * NUM_GRIDS * 64) * 4 / 1024 / 1024  # 64-dim 隐藏层

print(f"  激活值内存: ~{activations_mem:.2f} MB (估算)")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = model(X_dyn, X_static)
actual_peak = torch.cuda.max_memory_allocated() / 1024 / 1024

print(f"  实际峰值: {actual_peak:.2f} MB")
print(f"  参数+输入+激活: {param_mem + input_mem + activations_mem:.2f} MB")

# ============================================================================
# 6. 对比其他模型的内存增长模式
# ============================================================================
print("\n[6] 内存增长模式对比:")

class SimpleConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(2, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.fc = nn.Linear(32 + D_STATIC, 2)
    
    def forward(self, X_dyn, X_static):
        batch, num_grids, time_steps, channels = X_dyn.shape
        x = X_dyn.reshape(batch * num_grids, channels, time_steps)
        
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = x.mean(dim=2)  # Global pooling
        
        st_flat = X_static.reshape(batch * num_grids, -1)
        x = torch.cat([x, st_flat], dim=1)
        logits = self.fc(x)
        return logits.reshape(batch, num_grids, -1)

conv_model = SimpleConvNet().to(device)

print("  LSTM模型:")
for batch_size in [50, 200, 500]:
    X_dyn = torch.randn(batch_size, NUM_GRIDS, TIME_STEPS, 2, device=device)
    X_static = torch.randn(batch_size, NUM_GRIDS, D_STATIC, device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(X_dyn, X_static)
    mem = torch.cuda.max_memory_allocated() / 1024 / 1024
    print(f"    N={batch_size}: {mem:.0f} MB")

print("  CNN模型 (对比):")
for batch_size in [50, 200, 500]:
    X_dyn = torch.randn(batch_size, NUM_GRIDS, TIME_STEPS, 2, device=device)
    X_static = torch.randn(batch_size, NUM_GRIDS, D_STATIC, device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = conv_model(X_dyn, X_static)
    mem = torch.cuda.max_memory_allocated() / 1024 / 1024
    print(f"    N={batch_size}: {mem:.0f} MB")

# ============================================================================
# 7. 关键发现总结
# ============================================================================
print("\n" + "="*80)
print("📊 关键发现")
print("="*80)

print("""
SGD-LSTM 内存占用高的主要原因：

1️⃣ LSTM 的内部机制
   - LSTM 需要在前向传播中保存每个时间步的全部激活值
   - 用于反向传播计算梯度（虽然推理不需要梯度，但 CUDA 库仍会分配）
   - 每个时间步维护: 输入门、遗忘门、输出门的激活值
   
2️⃣ Dual LSTM 设计
   - 两个并行的 LSTM 各自处理 Traffic Congestion 和 Demand
   - 内存占用基本翻倍：~(单LSTM内存 × 2)
   
3️⃣ 张量维度分析
   - 输入: (batch_size, 256 grids, 48 timesteps, 2 channels)
   - LSTM 处理: (batch*grids, timesteps, 1) → (batch*grids, timesteps, 32)
   - 对于 batch=500: 500×256×48×32 ≈ 390M 个浮点数 ≈ 1.5GB 仅激活值
   
4️⃣ 内存线性增长特性
   - 参数数量少（13K），但激活值随批量大小线性增长
   - STGCN/GAT 使用图卷积/注意力，内存占用相对平缓
   - LSTM 在长序列上激活值占用主导

5️⃣ 与其他模型的对比
   - STGCN-250: 1.85ms, 84MB    (卷积层，内存高效)
   - SGD-LSTM:  36.56ms, 7776MB (循环层，内存开销大)
   - 比值: 内存 92.5x 更大，但速度只慢 19.8x
   
💡 建议：
   - 对长序列数据，LSTM 不是最优选择（内存/计算失衡）
   - CNN/图卷积更适合时空数据
   - 若必须用 LSTM，考虑：序列分割、模型量化、分布式处理
""")

print("="*80)
