#!/usr/bin/env python3
"""
分析 SGD-LSTM 内存占用高的原因 - 简化版
"""
import torch
import torch.nn as nn
import sys

# 确保输出不被缓冲
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)

def log_msg(msg):
    print(msg, flush=True)

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 配置
BATCH_SIZES = [50, 100, 200, 300, 500]
NUM_GRIDS = 256
TIME_STEPS = 48
D_STATIC = 5
HIDDEN_SIZE = 32

log_msg("="*80)
log_msg("SGD-LSTM 内存占用分析")
log_msg("="*80)

# ============================================================================
# DualRNNLSTM 模型
# ============================================================================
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

# 计算模型参数
total_params = sum(p.numel() for p in model.parameters())
param_mem_mb = total_params * 4 / 1024 / 1024

log_msg(f"\n[1] 模型信息")
log_msg(f"  总参数数: {total_params:,}")
log_msg(f"  参数内存: {param_mem_mb:.2f} MB")

# ============================================================================
# 测试不同批量大小的内存占用
# ============================================================================
log_msg(f"\n[2] 内存占用测试 (N=50-500):")
log_msg(f"  {'Batch':<6} {'输入MB':<10} {'峰值内存':<12} {'倍数':<8} {'总元素(M)':<12}")
log_msg(f"  {'-'*60}")

results = []
for batch_size in BATCH_SIZES:
    X_dyn = torch.randn(batch_size, NUM_GRIDS, TIME_STEPS, 2, device=device)
    X_static = torch.randn(batch_size, NUM_GRIDS, D_STATIC, device=device)
    
    input_mem_mb = (X_dyn.numel() + X_static.numel()) * 4 / 1024 / 1024
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    with torch.no_grad():
        _ = model(X_dyn, X_static)
    
    peak_mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    ratio = peak_mem_mb / input_mem_mb
    total_elems = batch_size * NUM_GRIDS * TIME_STEPS * 2 / 1e6
    
    log_msg(f"  {batch_size:<6} {input_mem_mb:<10.1f} {peak_mem_mb:<12.0f} {ratio:<8.1f}x {total_elems:<12.1f}")
    results.append((batch_size, input_mem_mb, peak_mem_mb, ratio))

# ============================================================================
# 分析
# ============================================================================
log_msg(f"\n[3] 内存成分分析 (N=500):")
batch_size = 500
X_dyn = torch.randn(batch_size, NUM_GRIDS, TIME_STEPS, 2, device=device)
X_static = torch.randn(batch_size, NUM_GRIDS, D_STATIC, device=device)

input_mem_mb = (X_dyn.numel() + X_static.numel()) * 4 / 1024 / 1024

# 估算激活值内存
act_mem_estimate = 0

# Reshaped 输入
act_mem_estimate += (batch_size * NUM_GRIDS * TIME_STEPS) * 4 / 1024 / 1024  # tc
act_mem_estimate += (batch_size * NUM_GRIDS * TIME_STEPS) * 4 / 1024 / 1024  # dm

# LSTM 输出序列 (每个时间步的输出)
act_mem_estimate += 2 * (batch_size * NUM_GRIDS * TIME_STEPS * HIDDEN_SIZE) * 4 / 1024 / 1024

# LSTM 隐藏状态和单元状态
act_mem_estimate += 2 * 2 * (batch_size * NUM_GRIDS * HIDDEN_SIZE) * 4 / 1024 / 1024

# MLP 中间层
act_mem_estimate += 2 * (batch_size * NUM_GRIDS * 64) * 4 / 1024 / 1024  # 64 dim hidden
act_mem_estimate += 2 * (batch_size * NUM_GRIDS * 2) * 4 / 1024 / 1024   # 输出层

total_estimate = param_mem_mb + input_mem_mb + act_mem_estimate

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = model(X_dyn, X_static)
actual_peak = torch.cuda.max_memory_allocated() / 1024 / 1024

log_msg(f"  参数内存:        {param_mem_mb:8.2f} MB")
log_msg(f"  输入数据:        {input_mem_mb:8.2f} MB")
log_msg(f"  激活值估算:      ~{act_mem_estimate:8.2f} MB")
log_msg(f"  总和估计:        {total_estimate:8.2f} MB")
log_msg(f"  实际峰值:        {actual_peak:8.2f} MB")

# ============================================================================
# 关键信息
# ============================================================================
log_msg(f"\n[4] 关键发现:")
log_msg(f"")
log_msg(f"🔴 LSTM 高内存的主要原因:")
log_msg(f"")
log_msg(f"1. LSTM 激活值")
log_msg(f"   - LSTM 需要保存每个时间步的中间激活值")
log_msg(f"   - 时间步长 48 + 隐藏维度 32 → 内存显著增加")
log_msg(f"   - Dual LSTM (2个并行) → 内存加倍")
log_msg(f"")
log_msg(f"2. 张量维度爆炸")
log_msg(f"   - 输入: ({batch_size}, {NUM_GRIDS}, {TIME_STEPS}, 2)")
log_msg(f"   - 处理: ({batch_size * NUM_GRIDS}, {TIME_STEPS}, 1) → ({batch_size * NUM_GRIDS}, {TIME_STEPS}, {HIDDEN_SIZE})")
log_msg(f"   - LSTM 激活值: {batch_size * NUM_GRIDS * TIME_STEPS * HIDDEN_SIZE / 1e6:.1f}M 浮点数")
log_msg(f"")
log_msg(f"3. N=500 时内存统计")
log_msg(f"   - 输入数据: {input_mem_mb:.1f} MB")
log_msg(f"   - 激活值: ~{act_mem_estimate:.1f} MB (输入的 {act_mem_estimate/input_mem_mb:.1f}倍)")
log_msg(f"   - 峰值内存: {actual_peak:.0f} MB")
log_msg(f"   - 内存系数: {actual_peak / input_mem_mb:.1f}x (相对输入)")
log_msg(f"")
log_msg(f"4. 与卷积网络对比")
log_msg(f"   - 卷积: 内存增长缓和（使用步长和池化）")
log_msg(f"   - LSTM: 内存线性增长（需保存全序列激活值）")
log_msg(f"   - 对长序列 (48步), LSTM 不是最优选择")
log_msg(f"")
log_msg(f"💡 优化建议:")
log_msg(f"   1. 序列分割: 将 48 步分成多个更小的块")
log_msg(f"   2. 梯度检查点: 牺牲时间换内存（但推理无效）")
log_msg(f"   3. 算法替代: 用 CNN/Attention/图卷积替代")
log_msg(f"   4. 量化: int8 或 float16 可减少 50% 内存")
log_msg(f"")
log_msg(f"="*80)

log_msg("\n✓ 分析完成")
