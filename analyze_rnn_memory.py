"""
对比分析：LSTM vs GRU 内存占用
"""
import torch
import torch.nn as nn

# 简化的 Dual RNN 模型定义
class DualRNNClassifier(nn.Module):
    def __init__(self, rnn_type='LSTM', hidden_size=32, num_layers=2, 
                 bidirectional=False, dropout=0.0, static_dim=5, mlp_hidden=64):
        super().__init__()
        self.rnn_type = rnn_type
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        
        # Traffic Congestion RNN
        if rnn_type == 'LSTM':
            self.rnn_tc = nn.LSTM(
                input_size=1, hidden_size=hidden_size, num_layers=num_layers,
                bidirectional=bidirectional, dropout=dropout, batch_first=True
            )
        elif rnn_type == 'GRU':
            self.rnn_tc = nn.GRU(
                input_size=1, hidden_size=hidden_size, num_layers=num_layers,
                bidirectional=bidirectional, dropout=dropout, batch_first=True
            )
        
        # Demand RNN
        if rnn_type == 'LSTM':
            self.rnn_dm = nn.LSTM(
                input_size=1, hidden_size=hidden_size, num_layers=num_layers,
                bidirectional=bidirectional, dropout=dropout, batch_first=True
            )
        elif rnn_type == 'GRU':
            self.rnn_dm = nn.GRU(
                input_size=1, hidden_size=hidden_size, num_layers=num_layers,
                bidirectional=bidirectional, dropout=dropout, batch_first=True
            )
        
        # MLP
        rnn_out_dim = hidden_size * (2 if bidirectional else 1)
        self.mlp = nn.Sequential(
            nn.Linear(rnn_out_dim * 2 + static_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 2),
        )
    
    def forward(self, X_dyn, X_static):
        batch, num_grids, time_steps, channels = X_dyn.shape
        tc = X_dyn[:, :, :, 0].reshape(batch * num_grids, time_steps, 1)
        dm = X_dyn[:, :, :, 1].reshape(batch * num_grids, time_steps, 1)
        
        if self.rnn_type == 'LSTM':
            _, (h_tc, _) = self.rnn_tc(tc)
            _, (h_dm, _) = self.rnn_dm(dm)
        else:  # GRU
            _, h_tc = self.rnn_tc(tc)
            _, h_dm = self.rnn_dm(dm)
        
        emb_tc = h_tc[-1]
        emb_dm = h_dm[-1]
        st_flat = X_static.reshape(batch * num_grids, -1)
        x = torch.cat([emb_tc, emb_dm, st_flat], dim=1)
        return self.mlp(x)

# 配置
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
X_dyn = torch.randn(12, 256, 48, 2, device=DEVICE)
X_static = torch.randn(12, 256, 5, device=DEVICE)

print("="*80)
print("LSTM vs GRU 内存占用对比")
print("="*80)
print(f"\n数据配置:")
print(f"  批量大小：12")
print(f"  网格数：256")
print(f"  时间步：48")
print(f"  通道数：2")
print(f"  设备：{DEVICE}")

configs = [
    {'rnn_type': 'LSTM', 'hidden_size': 32, 'num_layers': 1, 'bidirectional': False},
    {'rnn_type': 'GRU', 'hidden_size': 32, 'num_layers': 1, 'bidirectional': False},
    {'rnn_type': 'LSTM', 'hidden_size': 32, 'num_layers': 2, 'bidirectional': False},
    {'rnn_type': 'GRU', 'hidden_size': 32, 'num_layers': 2, 'bidirectional': False},
]

results = []

for config in configs:
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    
    model = DualRNNClassifier(**config).to(DEVICE)
    
    # 计算参数
    total_params = sum(p.numel() for p in model.parameters())
    model_size_mb = total_params * 4 / 1024 / 1024
    
    # 推理并记录内存
    with torch.no_grad():
        _ = model(X_dyn, X_static)
    
    torch.cuda.synchronize()
    peak_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    
    rnn_type = config['rnn_type']
    num_layers = config['num_layers']
    
    print(f"\n{rnn_type} (层数={num_layers}):")
    print(f"  参数量：{total_params:,}")
    print(f"  模型大小：{model_size_mb:.2f} MB")
    print(f"  峰值内存：{peak_memory_mb:.0f} MB")
    
    results.append({
        'type': rnn_type,
        'layers': num_layers,
        'params': total_params,
        'model_size_mb': model_size_mb,
        'peak_memory_mb': peak_memory_mb,
    })

# 对比分析
print("\n" + "="*80)
print("LSTM vs GRU 对比（相同配置）")
print("="*80)

for layers in [1, 2]:
    lstm_result = next(r for r in results if r['type'] == 'LSTM' and r['layers'] == layers)
    gru_result = next(r for r in results if r['type'] == 'GRU' and r['layers'] == layers)
    
    param_reduction = (1 - gru_result['params'] / lstm_result['params']) * 100
    mem_reduction = (1 - gru_result['peak_memory_mb'] / lstm_result['peak_memory_mb']) * 100
    
    print(f"\n{layers} 层 RNN:")
    print(f"  参数减少：{param_reduction:.1f}% ({lstm_result['params']:,} → {gru_result['params']:,})")
    print(f"  内存减少：{mem_reduction:.1f}% ({lstm_result['peak_memory_mb']:.0f} MB → {gru_result['peak_memory_mb']:.0f} MB)")

print("\n💡 结论：")
print("  GRU 有 3 个门（reset, update, new），LSTM 有 4 个门（input, forget, output, cell）")
print("  GRU 参数约为 LSTM 的 75%，内存占用相应减少")

