"""
η (Classification Threshold) Sensitivity Analysis
===================================================
固定训练好的 AGG-DGRU 模型，改变 η ∈ [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]，
每个 η 下重新筛选候选点 → NSGA-II → 记录 knee demand / Pareto HV / 候选点数量。
输出结果表 + 可视化图。
"""
import ast, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path

# ── 复用 run_agg_dgru_server.py 的数据加载 & 模型定义 ─────────────────────────
SERVER_SCRIPT = Path('/home/b5by/zhirong.b5by/work/willey revise/run_agg_dgru_server.py')
_text = SERVER_SCRIPT.read_text(encoding='utf-8')
_prefix = _text.split('# %% Cell 10')[0]
exec(_prefix, globals())   # 载入 X_dyn, X_static, neighbor_index, y, masks, build_model_from_params 等

# ── 载入 checkpoint ───────────────────────────────────────────────────────────
CKPT_PATH = Path(SAVE_DIR) / 'agg_dgru_trialbest_val_f1_macro_0.9024.pt'
checkpoint = torch.load(str(CKPT_PATH), map_location=DEVICE, weights_only=False)
params     = checkpoint['params']
T_eff      = int(params['fixed_len'])
X_dyn_eff  = X_dyn[:, :, :T_eff, :]

model = build_model_from_params(params)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

best_threshold = float(checkpoint.get('best_threshold', 0.5))
print(f'Checkpoint best_threshold: {best_threshold:.3f}')

# ── 从 panel['meta'] 提取 grid_ids ───────────────────────────────────────────
grid_ids = panel['meta']['grid_ids']   # list of Grid ID values, length = N

# ── 全图推理：获取所有有效节点的概率 ─────────────────────────────────────────
@torch.no_grad()
def get_all_probs():
    logits   = model(X_dyn_eff, X_static, neighbor_index)
    prob_pos = torch.softmax(logits, dim=-1)[..., 1]   # shape: (T, N)
    # 取 valid_mask 内的节点，跨时间步取平均概率
    vm = valid_mask.cpu().numpy()                      # (T, N)
    pp = prob_pos.cpu().numpy()                        # (T, N)
    N  = pp.shape[1]
    node_prob = np.zeros(N, dtype=np.float32)
    node_count = np.zeros(N, dtype=np.int32)
    for t in range(pp.shape[0]):
        valid_nodes = np.where(vm[t])[0]
        node_prob[valid_nodes]  += pp[t, valid_nodes]
        node_count[valid_nodes] += 1
    valid_any = node_count > 0
    node_prob[valid_any] /= node_count[valid_any]
    return node_prob, valid_any

node_prob, valid_any = get_all_probs()
print(f'有效节点数: {valid_any.sum()}')
print(f'概率范围: [{node_prob[valid_any].min():.3f}, {node_prob[valid_any].max():.3f}]')

# ── 载入原始数据，构建节点特征查询表 ─────────────────────────────────────────
RAW_PATH   = Path('/home/b5by/zhirong.b5by/work/willey revise/Shanghaidata_final.csv')
NOISE_PATH = Path('/home/b5by/zhirong.b5by/work/willey revise/noise.csv')
df_raw   = pd.read_csv(RAW_PATH).reset_index(drop=True)
df_noise = pd.read_csv(NOISE_PATH, encoding='utf-8-sig')

def seq_mean(s):
    if pd.isna(s): return 0.0
    try:
        arr = list(ast.literal_eval(str(s)))
        return float(np.mean(arr)) if arr else 0.0
    except: return 0.0

df_raw['d_mean'] = df_raw['Demand'].apply(seq_mean)

# 按 Grid ID 聚合 noise
if 'Grid ID' in df_noise.columns and 'noise' in df_noise.columns:
    noise_agg = df_noise.groupby('Grid ID')['noise'].mean().reset_index()
    df_raw = df_raw.merge(noise_agg, on='Grid ID', how='left')
if 'noise' not in df_raw.columns:
    df_raw['noise'] = 0.5

price_col = 'Avg_House_Price'
dist_col  = 'Dist_km'
df_raw[price_col] = pd.to_numeric(df_raw[price_col], errors='coerce')
df_raw[dist_col]  = pd.to_numeric(df_raw[dist_col],  errors='coerce')
df_raw['noise']   = pd.to_numeric(df_raw['noise'],    errors='coerce')

# 节点索引 → raw data 行映射（grid_ids 由 run_agg_dgru_server.py 建立）
# grid_ids: list of Grid ID values, length = N
node_to_raw = {}
for node_i, gid in enumerate(grid_ids):
    rows = df_raw.index[df_raw['Grid ID'] == gid].tolist()
    if rows:
        node_to_raw[node_i] = rows[0]   # 取第一行（静态属性）

print(f'节点→原始行映射: {len(node_to_raw)} / {len(grid_ids)}')

# ── NSGA-II 设置（与 supplementary_experiments.ipynb 保持一致）──────────────
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.optimize import minimize
from pymoo.termination import get_termination
try:
    from pymoo.indicators.hv import HV
except ImportError:
    from pymoo.performance_indicator.hv import Hypervolume as HV

K_SELECT  = 30
POP_SIZE  = 160
N_GEN     = 200
SEED_NSGA = 42

class LocationSelection(Problem):
    def __init__(self, d, c, p, k, K):
        super().__init__(n_var=len(d), n_obj=2, xl=0.0, xu=1.0)
        self.d, self.c, self.p, self.k, self.K = d, c, p, k, K
    def _evaluate(self, X, out, *args, **kwargs):
        sel = X > 0.5
        td  = -(sel * self.d).sum(axis=1)
        nc  = (sel * self.c).sum(axis=1) / np.maximum(sel.sum(axis=1), 1)
        out["F"] = np.column_stack([td, nc])

class ExactKRepair(Repair):
    def __init__(self, K):
        super().__init__()
        self.K = K
    def _do(self, problem, pop, **kwargs):
        X = pop if isinstance(pop, np.ndarray) else pop.get('X')
        for i in range(len(X)):
            x = (X[i] >= 0.5).astype(float)
            s = int(x.sum())
            if s > self.K:
                on = np.where(x == 1)[0]
                drop = np.random.choice(len(on), s - self.K, replace=False)
                x[on[drop]] = 0.0
            elif s < self.K:
                off = np.where(x == 0)[0]
                add = np.random.choice(len(off), self.K - s, replace=False)
                x[off[add]] = 1.0
            X[i] = x
        if not isinstance(pop, np.ndarray):
            pop.set('X', X)
        return pop

def run_nsga2(d, c, p, k, K=K_SELECT, pop_size=POP_SIZE, n_gen=N_GEN, seed=SEED_NSGA):
    n = len(d)
    problem = LocationSelection(d, c, p, k, K)
    repair  = ExactKRepair(K)
    algo    = NSGA2(pop_size=pop_size, repair=repair)
    res     = minimize(problem, algo, get_termination('n_gen', n_gen),
                       seed=seed, verbose=False, save_history=False)
    F = res.F
    td_vals = -F[:, 0]
    nc_vals =  F[:, 1]
    metrics = pd.DataFrame({'total_demand': td_vals, 'avg_noise': nc_vals})
    metrics = metrics.sort_values('avg_noise').reset_index(drop=True)
    n_norm = (metrics['avg_noise']   - metrics['avg_noise'].min())   / (metrics['avg_noise'].max()   - metrics['avg_noise'].min() + 1e-9)
    d_norm = (metrics['total_demand']- metrics['total_demand'].min())/ (metrics['total_demand'].max()- metrics['total_demand'].min()+ 1e-9)
    knee_idx = int(np.argmin(np.sqrt(n_norm**2 + (1 - d_norm)**2)))
    ref_pt  = np.array([metrics['avg_noise'].max() * 1.1,
                        (-F[:, 0]).max() * 1.1])  # placeholder HV ref
    try:
        hv_ref = np.array([metrics['avg_noise'].max() * 1.1,
                           metrics['total_demand'].max() * 1.1])
        ind    = HV(ref_point=hv_ref)
        hv_val = ind.do(np.column_stack([metrics['avg_noise'].values,
                                         -metrics['total_demand'].values]))
    except Exception:
        hv_val = 0.0
    X_bin = (res.X > 0.5).astype(int)
    knee_X = X_bin[np.argmin(np.sqrt(n_norm**2 + (1 - d_norm)**2))]
    return knee_X, metrics, knee_idx, hv_val

# ── η 敏感性实验（5 seeds × 10 η）────────────────────────────────────────────
ETA_LIST  = [0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
SEEDS     = [42, 0, 1, 2, 3]
OUT_DIR   = Path('/home/b5by/zhirong.b5by/work/willey revise/sensitivity_figs')

raw_records = []
print(f'\n=== η 敏感性实验（{len(SEEDS)} seeds × {len(ETA_LIST)} η）===')

for eta in ETA_LIST:
    cand_nodes = [ni for ni in range(len(grid_ids))
                  if valid_any[ni] and node_prob[ni] >= eta and ni in node_to_raw]
    n_cand = len(cand_nodes)

    if n_cand < K_SELECT:
        print(f'η={eta:.3f} | 候选点 {n_cand} < K={K_SELECT}，跳过')
        for sd in SEEDS:
            raw_records.append({'eta': eta, 'seed': sd, 'n_cand': n_cand,
                                 'knee_demand': np.nan, 'avg_noise': np.nan, 'hv': np.nan})
        continue

    raw_rows = [node_to_raw[ni] for ni in cand_nodes]
    sub = df_raw.iloc[raw_rows].reset_index(drop=True)
    d = sub['d_mean'].fillna(0).to_numpy(dtype=float)
    c = sub['noise'].fillna(sub['noise'].mean()).to_numpy(dtype=float)
    p = sub[price_col].fillna(sub[price_col].median()).to_numpy(dtype=float)
    k = sub[dist_col].fillna(sub[dist_col].median()).to_numpy(dtype=float)

    for sd in SEEDS:
        try:
            _, metrics, ki, hv = run_nsga2(d, c, p, k, K=K_SELECT, seed=sd)
            knee_d = metrics['total_demand'].iloc[ki]
            knee_n = metrics['avg_noise'].iloc[ki]
            print(f'  η={eta:.3f} seed={sd} | n_cand={n_cand} | demand={knee_d:.0f} | HV={hv:.3e}')
            raw_records.append({'eta': eta, 'seed': sd, 'n_cand': n_cand,
                                 'knee_demand': knee_d, 'avg_noise': knee_n, 'hv': hv})
        except Exception as e:
            print(f'  η={eta:.3f} seed={sd} | 失败: {e}')
            raw_records.append({'eta': eta, 'seed': sd, 'n_cand': n_cand,
                                 'knee_demand': np.nan, 'avg_noise': np.nan, 'hv': np.nan})

# ── 聚合：均值 ± std ──────────────────────────────────────────────────────────
df_raw_rec = pd.DataFrame(raw_records)
df_raw_rec.to_csv(OUT_DIR / 'eta_sensitivity_raw.csv', index=False)

df_res = (df_raw_rec.groupby('eta')
          .agg(n_cand       =('n_cand',      'first'),
               demand_mean  =('knee_demand', 'mean'),
               demand_std   =('knee_demand', 'std'),
               noise_mean   =('avg_noise',   'mean'),
               noise_std    =('avg_noise',   'std'),
               hv_mean      =('hv',          'mean'),
               hv_std       =('hv',          'std'))
          .reset_index())
df_res.to_csv(OUT_DIR / 'eta_sensitivity_results.csv', index=False)
print(f'\n=== 聚合结果 ===')
print(df_res[['eta','n_cand','demand_mean','demand_std','hv_mean','hv_std']].to_string(index=False))

# ── 可视化（均值 ± 1σ 误差带）────────────────────────────────────────────────
vd = df_res.dropna(subset=['demand_mean']).reset_index(drop=True)
FS = 14

# x 轴刻度：所有测试的 η 值
x_ticks = vd['eta'].tolist()
x_labels = [str(v) for v in x_ticks]

fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)
fig.subplots_adjust(wspace=0.42)

def style_ax(ax, ylabel):
    # 只标 our setting，不标"best"（避免误导）
    ax.axvline(best_threshold, color='#c0392b', linestyle='--', linewidth=1.8,
               label=f'Our setting (η={best_threshold:.3f})', zorder=4)
    ax.set_xlabel('Classification Threshold η', fontsize=FS)
    ax.set_ylabel(ylabel, fontsize=FS)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=45, fontsize=11)
    ax.tick_params(axis='y', labelsize=FS)
    ax.grid(True, alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=10, loc='best')

# our setting 对应行
our_row = vd[np.isclose(vd['eta'], best_threshold, atol=0.005)]

# (a) 候选点数量
axes[0].plot(vd['eta'], vd['n_cand'], marker='o', linewidth=2, color='#2c7bb6')
if not our_row.empty:
    axes[0].scatter([best_threshold], [our_row['n_cand'].values[0]],
                    color='#c0392b', s=80, zorder=5)
style_ax(axes[0], 'Number of Candidate Sites')

# (b) Knee demand 均值 ± std
dm = vd['demand_mean'] / 1000
ds = vd['demand_std']  / 1000
axes[1].plot(vd['eta'], dm, marker='o', linewidth=2, color='#2c7bb6')
axes[1].fill_between(vd['eta'], dm - ds, dm + ds, alpha=0.2, color='#2c7bb6')
if not our_row.empty:
    ov = our_row['demand_mean'].values[0] / 1000
    axes[1].scatter([best_threshold], [ov], color='#c0392b', s=80, zorder=5)
    axes[1].annotate(f'{ov:.1f}k', xy=(best_threshold, ov),
                     xytext=(6, 6), textcoords='offset points',
                     fontsize=11, color='#c0392b', fontweight='bold')
style_ax(axes[1], 'Knee Total UAM Demand (k)')

# (c) Pareto HV 均值 ± std
hm = vd['hv_mean']
hs = vd['hv_std']
axes[2].plot(vd['eta'], hm, marker='o', linewidth=2, color='#2c7bb6')
axes[2].fill_between(vd['eta'], hm - hs, hm + hs, alpha=0.2, color='#2c7bb6')
if not our_row.empty:
    ov_hv = our_row['hv_mean'].values[0]
    axes[2].scatter([best_threshold], [ov_hv], color='#c0392b', s=80, zorder=5)
    axes[2].annotate(f'{ov_hv:.2e}', xy=(best_threshold, ov_hv),
                     xytext=(6, 6), textcoords='offset points',
                     fontsize=11, color='#c0392b', fontweight='bold')
style_ax(axes[2], 'Pareto Hypervolume (HV)')

for ext in ['png', 'svg']:
    fig.savefig(OUT_DIR / f'eta_sensitivity.{ext}', bbox_inches='tight')
plt.close(fig)
print(f'\n图已保存: {OUT_DIR}/eta_sensitivity.png / .svg')
print(f'Our setting η={best_threshold:.3f} | Best HV η={best_eta:.3f}')
