import json

nb = {
 'nbformat': 4, 'nbformat_minor': 5,
 'metadata': {'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
              'language_info': {'name':'python','version':'3.11.0'}},
 'cells': []
}

def code_cell(src):
    return {'cell_type':'code','id':f'cell-{len(nb["cells"])}',
            'metadata':{},'source':src,'outputs':[],'execution_count':None}
def md_cell(src):
    return {'cell_type':'markdown','id':f'cell-{len(nb["cells"])}','metadata':{},'source':src}

# ── Cell 0 ──────────────────────────────────────────────────────────────────
nb['cells'].append(code_cell(
"""# ============================================================
# 0. 公共依赖 & 数据载入
# ============================================================
import ast, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
try:
    from pymoo.indicators.hv import HV
except ImportError:
    from pymoo.performance_indicator.hv import Hypervolume as HV

RANK_PATH  = Path('/home/b5by/zhirong.b5by/work/willey revise/predictions_shanghai_ranked.csv')
RAW_PATH   = Path('/home/b5by/zhirong.b5by/work/willey revise/Shanghaidata_final.csv')
NOISE_PATH = Path('/home/b5by/zhirong.b5by/work/willey revise/noise.csv')
OUTPUT_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/sensitivity_figs')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df_rank  = pd.read_csv(RANK_PATH)
df_raw   = pd.read_csv(RAW_PATH).reset_index(drop=True)
df_noise = pd.read_csv(NOISE_PATH, encoding='utf-8-sig')

def seq_mean(s):
    if pd.isna(s): return 0.0
    try:
        arr = list(ast.literal_eval(str(s)))
        return float(np.mean(arr)) if arr else 0.0
    except: return 0.0

cand      = df_rank[df_rank.get('selected', 0) == 1].copy()
cand_rows = df_raw.iloc[cand['idx'].astype(int)].reset_index(drop=True)
cand_rows['d_mean'] = cand_rows['Demand'].apply(seq_mean)

price = cand_rows['Avg_House_Price'].astype(float)
price = price.fillna(price.median())
dist  = cand_rows['Dist_km'].astype(float)
dist  = dist.fillna(dist.median())

D_BASE = cand_rows['d_mean'].to_numpy()
P_BASE = price.to_numpy()
K_BASE = dist.to_numpy()

# 正确的噪音变量：noise 列（0-1 综合评分）
noise_col = cand_rows['noise'].astype(float)
C_BASE = noise_col.fillna(noise_col.mean()).to_numpy()

N_CAND = len(D_BASE)
print(f'候选点数量: {N_CAND}')
print(f'需求范围:   [{D_BASE.min():.2f}, {D_BASE.max():.2f}]')
print(f'噪音范围:   [{C_BASE.min():.4f}, {C_BASE.max():.4f}]  (noise 列, 0-1 综合评分)')
"""))

# ── Cell 1 ──────────────────────────────────────────────────────────────────
nb['cells'].append(code_cell(
"""# ============================================================
# 1. 噪音子因素准备（实验二专用）
# noise = w_FAR*FAR* + w_bld*building_type_score + w_grn*(1-GRN*)
# ============================================================
noise_agg = (df_noise[df_noise['Grid ID'] != -1]
             .groupby('Grid ID')
             .agg(plot_ratio=('plot ratio','mean'),
                  greening_rate=('greening rate','mean'),
                  building_type_score=('building_type_score','mean'))
             .reset_index())

merged = cand_rows.merge(noise_agg, on='Grid ID', how='left')
mask   = merged['plot_ratio'].notna().values
print(f'成功匹配子因素: {mask.sum()}/187，未匹配: {(~mask).sum()} 个（实验二中排除）')

def qscale_arr(arr):
    s = pd.Series(arr)
    q5, q95 = s.quantile(0.05), s.quantile(0.95)
    return (s.clip(q5, q95) - q5) / (q95 - q5 + 1e-9)

FAR_NORM = qscale_arr(merged.loc[mask, 'plot_ratio'].values).values
GRN_NORM = qscale_arr(merged.loc[mask, 'greening_rate'].values).values
BLD_RAW  = merged.loc[mask, 'building_type_score'].values

D_SUB = D_BASE[mask]
P_SUB = P_BASE[mask]
K_SUB = K_BASE[mask]
N_SUB = int(mask.sum())

def make_noise(w_far, w_bld, w_grn):
    return np.clip(w_far*FAR_NORM + w_bld*BLD_RAW + w_grn*(1-GRN_NORM), 0, 1)

print(f'基准权重(0.5/0.3/0.2) 噪音范围: {make_noise(0.5,0.3,0.2).min():.3f} - {make_noise(0.5,0.3,0.2).max():.3f}')
"""))

# ── Cell 2 ──────────────────────────────────────────────────────────────────
nb['cells'].append(code_cell(
"""# ============================================================
# 2. 公共工具函数
# ============================================================
class FixedKRepair(Repair):
    def __init__(self, K, importance=None):
        super().__init__()
        self.K = K; self.importance = importance
    def _do(self, problem, pop, **kwargs):
        X = pop if isinstance(pop, np.ndarray) else pop.get('X')
        for i in range(len(X)):
            x = (X[i] >= 0.5).astype(int); s = x.sum()
            if s > self.K:
                idx1 = np.where(x==1)[0]
                drop = (np.argsort(self.importance[idx1])
                        if self.importance is not None
                        else np.random.choice(len(idx1), s-self.K, replace=False))
                x[idx1[np.asarray(drop).flat[:s-self.K]]] = 0
            elif s < self.K:
                idx0 = np.where(x==0)[0]
                add = (np.argsort(-self.importance[idx0])
                       if self.importance is not None
                       else np.random.choice(len(idx0), self.K-s, replace=False))
                x[idx0[np.asarray(add).flat[:self.K-s]]] = 1
            X[i] = x
        return X

class LocationProblem(Problem):
    def __init__(self, d, c, p, k):
        super().__init__(n_var=len(d), n_obj=4, xl=0, xu=1, type_var=float)
        self.d=d; self.c=c; self.p=p; self.k=k
    def _evaluate(self, X, out, *args, **kwargs):
        Xb = (X>=0.5).astype(int)
        out['F'] = np.column_stack([-(Xb*self.d).sum(axis=1),
                                     (Xb*self.c).sum(axis=1),
                                     (Xb*self.p).sum(axis=1),
                                     (Xb*self.k).sum(axis=1)])

def run_nsga2(d, c, p, k, K=30, pop_size=160, n_gen=200, seed=42):
    problem = LocationProblem(d, c, p, k)
    algo    = NSGA2(pop_size=pop_size, repair=FixedKRepair(K, importance=d))
    res = minimize(problem, algo, get_termination('n_gen', n_gen),
                   seed=seed, verbose=False, save_history=False)
    X_last = res.pop.get('X')
    Xbin   = FixedKRepair(K, d)._do(problem, (X_last>=0.5).astype(int))
    total_d=(Xbin*d).sum(axis=1); avg_c=(Xbin*c).sum(axis=1)/K
    total_p=(Xbin*p).sum(axis=1); total_k=(Xbin*k).sum(axis=1)
    pts    = np.column_stack([avg_c, -total_d])
    nd_idx = NonDominatedSorting().do(pts, only_non_dominated_front=True)
    metrics = pd.DataFrame({'total_demand':total_d[nd_idx],'avg_noise':avg_c[nd_idx],
                             'total_price':total_p[nd_idx],'total_dist':total_k[nd_idx]}).reset_index(drop=True)
    mn,mx=avg_c.min(),avg_c.max(); dn,dx=total_d.min(),total_d.max()
    n_norm=(metrics['avg_noise']-mn)/max(mx-mn,1e-12)
    d_norm=(dx-metrics['total_demand'])/max(dx-dn,1e-12)
    knee_idx=int(np.argmin(np.sqrt(n_norm**2+d_norm**2)))
    F4=np.column_stack([-total_d[nd_idx],avg_c[nd_idx],total_p[nd_idx],total_k[nd_idx]])
    ref=F4.max(axis=0)+1.0
    hv_val=float(HV(ref_point=ref).do(F4))
    return Xbin[nd_idx], metrics, knee_idx, hv_val

def jaccard(a, b):
    a,b=set(np.where(a==1)[0]),set(np.where(b==1)[0])
    if not a and not b: return 1.0
    return len(a&b)/len(a|b)

def jaccard_matrix(knee_dict):
    keys=list(knee_dict.keys()); n=len(keys); mat=np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            mat[i,j]=jaccard(knee_dict[keys[i]],knee_dict[keys[j]])
    return keys, mat

def plot_jaccard_heatmap(ax, keys, mat, xlabels=None, ylabels=None):
    im=ax.imshow(mat,vmin=0,vmax=1,cmap='RdYlGn')
    xl = xlabels if xlabels else [str(k) for k in keys]
    yl = ylabels if ylabels else [str(k) for k in keys]
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(xl,rotation=45,ha='right')
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(yl)
    for i in range(len(keys)):
        for j in range(len(keys)):
            ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=9)
    return im

print('✅ 公共工具定义完成')
"""))

# ── Cell 3: Exp1 run ────────────────────────────────────────────────────────
nb['cells'].append(md_cell('---\n## 实验一：站点数量 K 的影响'))
nb['cells'].append(code_cell(
"""# ============================================================
# 实验一：K ∈ {5,10,20,30,40,50,60}（与 run_K_sensitivity.py 保持同一网格，
# 避免两处分析用不同粒度导致拐点判断不一致）
# 噪音变量：noise 列（0-1 综合评分）
# ============================================================
K_LIST = [5, 10, 20, 30, 40, 50, 60]
k_res  = {}
for K in K_LIST:
    Xbin, metrics, ki, hv = run_nsga2(D_BASE, C_BASE, P_BASE, K_BASE,
                                       K=K, pop_size=160, n_gen=200, seed=42)
    k_res[K] = (Xbin, metrics, ki, hv)
    print(f'K={K:2d}  HV={hv:.4e}  '
          f'knee_demand={metrics["total_demand"].iloc[ki]:.2f}  '
          f'knee_noise={metrics["avg_noise"].iloc[ki]:.4f}')
print('\\n✅ 实验一运行完成')
"""))

# ── Cell 4: Exp1 plots ──────────────────────────────────────────────────────
nb['cells'].append(code_cell(
"""knee_demand_k=[k_res[K][1]['total_demand'].iloc[k_res[K][2]] for K in K_LIST]
knee_noise_k =[k_res[K][1]['avg_noise'].iloc[k_res[K][2]]   for K in K_LIST]
knee_price_k =[k_res[K][1]['total_price'].iloc[k_res[K][2]] for K in K_LIST]
knee_dist_k  =[k_res[K][1]['total_dist'].iloc[k_res[K][2]]  for K in K_LIST]
hvs_k        =[k_res[K][3] for K in K_LIST]

# K 的选择不能只看需求（demand 单调增，只能说明"新增站点带来的新增需求变少"）；
# 还要结合最终目标值 Pareto HV（把 noise+price+dist+demand 四个目标一起打包）。
# 两条曲线各自用弦距离拐点法('kneedle')独立计算：demand 是凹曲线(边际递减)，
# HV 是凸曲线(随K加速增长，因为价格/距离总量都随K单调放大)；两者同时出现最大
# 偏离的 K，才说明"收益还没饱和、代价还没失控"，比单看需求更可信。
K_arr_k=np.array(K_LIST,dtype=float)
K_norm_k=(K_arr_k-K_arr_k[0])/(K_arr_k[-1]-K_arr_k[0])
D_arr_k=np.array(knee_demand_k,dtype=float)
D_norm_k=(D_arr_k-D_arr_k[0])/(D_arr_k[-1]-D_arr_k[0])
demand_perp_k=np.abs(K_norm_k-D_norm_k)/np.sqrt(2)
DEMAND_ELBOW_K=K_LIST[int(np.argmax(demand_perp_k))]
H_arr_k=np.array(hvs_k,dtype=float)
H_norm_k=(H_arr_k-H_arr_k[0])/(H_arr_k[-1]-H_arr_k[0])
hv_perp_k=np.abs(K_norm_k-H_norm_k)/np.sqrt(2)
ELBOW_K=K_LIST[int(np.argmax(hv_perp_k))]
print(f'需求侧拐点(仅参考,忽略价格/距离/整体目标): K={DEMAND_ELBOW_K}')
print(f'Pareto-HV拐点(最终推荐,综合四个目标)      : K={ELBOW_K}')

# 图1-1 帕累托前沿
fig, ax = plt.subplots(figsize=(8,5), dpi=150)
for K in K_LIST:
    Xbin,metrics,ki,hv = k_res[K]
    df_s=metrics.sort_values('avg_noise')
    is_rec=(K==ELBOW_K)
    ax.plot(df_s['avg_noise'],df_s['total_demand'],linewidth=2.5 if is_rec else 1.2,
            alpha=1.0 if is_rec else 0.5,label=f'K={K}'+(' (recommended)' if is_rec else ''))
    ax.scatter(metrics['avg_noise'].iloc[ki],metrics['total_demand'].iloc[ki],
               marker='*',s=260 if is_rec else 120,zorder=5)
ax.set_xlabel('Average Noise per Site'); ax.set_ylabel('Total Demand (model-predicted, unit unverified)')
ax.set_title(f'Pareto Fronts under Different Vertiport Quantities K  (* = Knee Point, K={ELBOW_K} recommended)')
ax.legend(loc='best',ncol=2,fontsize=9); ax.grid(True,alpha=0.3)
plt.tight_layout(); plt.savefig(OUTPUT_DIR/'exp1_K_pareto_fronts.png',bbox_inches='tight'); plt.show()

# 图1-2 膝点指标（红色虚线 = 推荐的 K）
fig,axes=plt.subplots(2,2,figsize=(11,7),dpi=150)
for ax,(vals,ylabel,title) in zip(axes.flat,[
    (knee_demand_k,'Total Demand @ Knee (unit unverified)','Demand vs K'),
    (knee_noise_k,'Avg Noise @ Knee','Noise vs K'),
    (knee_price_k,'Total Price @ Knee','Price vs K'),
    (knee_dist_k,'Total Distance @ Knee','Distance vs K')]):
    ax.plot(K_LIST,vals,marker='o',linewidth=2)
    ax.axvline(ELBOW_K,color='tab:red',linestyle='--',linewidth=1.2,alpha=0.8)
    ax.set_xlabel('K'); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(True,alpha=0.3)
plt.suptitle(f'Effect of K on Knee-Point Siting Metrics  (dashed line = recommended K={ELBOW_K})',fontsize=14,y=1.01)
plt.tight_layout(); plt.savefig(OUTPUT_DIR/'exp1_K_knee_metrics.png',bbox_inches='tight'); plt.show()

# 图1-3 边际收益(demand) vs 边际代价(Pareto HV)
# 只看左图会误以为"边际需求下降就该停在这"，但下降是连续的、没有硬拐点；
# 要等右图 HV 边际增量在同一区间跳变，才说明这是"收益边际递减 + 代价边际加速"
# 同时发生的位置，才是真正该停的 K。
marginal_d=np.diff(knee_demand_k)/np.diff(K_LIST)
marginal_h=np.diff(hvs_k)/np.diff(K_LIST)
k_mid=[(K_LIST[i]+K_LIST[i+1])/2 for i in range(len(K_LIST)-1)]
bar_colors_k=['tab:green' if K_LIST[i+1]==ELBOW_K else 'tab:red' if K_LIST[i]>=ELBOW_K else 'tab:blue'
              for i in range(len(K_LIST)-1)]
fig,axes=plt.subplots(1,2,figsize=(13,4.5),dpi=150)
bars=axes[0].bar(k_mid,marginal_d,width=2.8,color=bar_colors_k,edgecolor='black',alpha=0.8)
axes[0].axhline(0,color='black',linewidth=0.8)
for bar,v in zip(bars,marginal_d):
    axes[0].text(bar.get_x()+bar.get_width()/2,bar.get_height()+max(marginal_d)*0.01,
            f'{v:.1f}',ha='center',va='bottom',fontsize=9)
axes[0].set_xlabel('K (midpoint)'); axes[0].set_ylabel('Marginal Demand Gain per Site (unit unverified)')
axes[0].set_title('Benefit side: demand growth flattens'); axes[0].grid(True,alpha=0.3,axis='y')

bars2=axes[1].bar(k_mid,marginal_h,width=2.8,color=bar_colors_k,edgecolor='black',alpha=0.8)
for bar,v in zip(bars2,marginal_h):
    axes[1].text(bar.get_x()+bar.get_width()/2,bar.get_height()+max(marginal_h)*0.01,
            f'{v:.2e}',ha='center',va='bottom',fontsize=8)
axes[1].set_xlabel('K (midpoint)'); axes[1].set_ylabel('Marginal Pareto-HV Gain per Site')
axes[1].set_title('Cost side: multi-objective footprint accelerates'); axes[1].grid(True,alpha=0.3,axis='y')
plt.suptitle(f'Recommended K={ELBOW_K}: demand gain still large & before Pareto-HV growth accelerates',fontsize=13,y=1.03)
plt.tight_layout()
plt.savefig(OUTPUT_DIR/'exp1_K_marginal_return.png',bbox_inches='tight'); plt.show()

# 图1-4 Jaccard
knee_sites_k={K:k_res[K][0][k_res[K][2]] for K in K_LIST}
keys_k,jac_k=jaccard_matrix(knee_sites_k)
fig,ax=plt.subplots(figsize=(7,6),dpi=150)
im=plot_jaccard_heatmap(ax,K_LIST,jac_k,xlabels=[f'K={k}' for k in K_LIST],ylabels=[f'K={k}' for k in K_LIST])
plt.colorbar(im,ax=ax,label='Jaccard Similarity')
ax.set_title('Site Overlap between Knee Solutions at Different K')
plt.tight_layout(); plt.savefig(OUTPUT_DIR/'exp1_K_jaccard.png',bbox_inches='tight'); plt.show()

summary_k=pd.DataFrame({'K':K_LIST,'knee_total_demand':knee_demand_k,'knee_avg_noise':knee_noise_k,
    'knee_total_price':knee_price_k,'knee_total_dist':knee_dist_k,'pareto_hv':hvs_k,
    'demand_elbow_perp':demand_perp_k,'hv_elbow_perp':hv_perp_k})
summary_k.to_csv(OUTPUT_DIR/'exp1_K_summary.csv',index=False)
print(summary_k.to_string(index=False))
print(f'\\n需求侧拐点(参考) K={DEMAND_ELBOW_K}  |  Pareto-HV拐点(最终推荐) K={ELBOW_K}')
"""))

# ── Cell 5: Exp2 ────────────────────────────────────────────────────────────
nb['cells'].append(md_cell(
'---\n## 实验二：噪音模型权重敏感性\n\n'
'公式：`noise = w_FAR * FAR* + w_bld * building_type_score + w_grn * (1 - GRN*)`\n\n'
'基准：`(w_FAR=0.5, w_bld=0.3, w_grn=0.2)`'))
nb['cells'].append(code_cell(
"""# ============================================================
# 实验二：噪音模型权重敏感性
# 7 种权重方案，均满足 w_far + w_bld + w_grn = 1
# 在 174 个有子因素数据的候选点上运行，K=30
# ============================================================
WEIGHT_SCENARIOS = {
    'FAR-only(1,0,0)':      (1.00, 0.00, 0.00),
    'FAR-heavy(.7,.2,.1)':  (0.70, 0.20, 0.10),
    'Base(.5,.3,.2)':        (0.50, 0.30, 0.20),
    'Equal(.33,.33,.33)':   (1/3,  1/3,  1/3 ),
    'Bld-heavy(.2,.6,.2)':  (0.20, 0.60, 0.20),
    'Grn-heavy(.2,.2,.6)':  (0.20, 0.20, 0.60),
    'Grn-only(0,0,1)':      (0.00, 0.00, 1.00),
}

w_res = {}
print(f'候选点子集大小: {N_SUB}')
for label, (wf, wb, wg) in WEIGHT_SCENARIOS.items():
    noise_w = make_noise(wf, wb, wg)
    Xbin, metrics, ki, hv = run_nsga2(D_SUB, noise_w, P_SUB, K_SUB,
                                       K=30, pop_size=160, n_gen=200, seed=42)
    w_res[label] = (Xbin, metrics, ki, hv)
    print(f'{label:28s}  HV={hv:.4e}  '
          f'knee_demand={metrics["total_demand"].iloc[ki]:.2f}  '
          f'knee_noise={metrics["avg_noise"].iloc[ki]:.4f}')
print('\\n✅ 实验二运行完成')
"""))

nb['cells'].append(code_cell(
"""labels      = list(w_res.keys())
short_lbls  = [l.split('(')[0] for l in labels]
knee_demand_w=[w_res[l][1]['total_demand'].iloc[w_res[l][2]] for l in labels]
knee_noise_w =[w_res[l][1]['avg_noise'].iloc[w_res[l][2]]   for l in labels]
hvs_w        =[w_res[l][3] for l in labels]

fig, axes = plt.subplots(1, 3, figsize=(17, 5), dpi=150)

# 左：帕累托前沿
for l in labels:
    Xbin,metrics,ki,_ = w_res[l]
    df_s=metrics.sort_values('avg_noise')
    axes[0].plot(df_s['avg_noise'],df_s['total_demand'],linewidth=2,label=l.split('(')[0])
    axes[0].scatter(metrics['avg_noise'].iloc[ki],metrics['total_demand'].iloc[ki],marker='*',s=160,zorder=5)
axes[0].set_xlabel('Average Noise'); axes[0].set_ylabel('Total Demand')
axes[0].set_title('Pareto Fronts (vary noise weights)')
axes[0].legend(fontsize=7); axes[0].grid(True,alpha=0.3)

# 中：膝点指标
x_pos=range(len(labels))
axes[1].bar(x_pos,knee_demand_w,alpha=0.7,label='Demand')
ax2=axes[1].twinx()
ax2.plot(x_pos,knee_noise_w,marker='s',color='tab:orange',linewidth=2,linestyle='--',label='Noise')
axes[1].set_xticks(x_pos); axes[1].set_xticklabels(short_lbls,rotation=30,ha='right',fontsize=8)
axes[1].set_ylabel('Total Demand @ Knee'); ax2.set_ylabel('Avg Noise @ Knee')
axes[1].set_title('Knee Metrics vs Weight Scenario')
l1,lb1=axes[1].get_legend_handles_labels(); l2,lb2=ax2.get_legend_handles_labels()
axes[1].legend(l1+l2,lb1+lb2,fontsize=9); axes[1].grid(True,alpha=0.3,axis='y')

# 右：Jaccard
knee_sites_w={l:w_res[l][0][w_res[l][2]] for l in labels}
_,jac_w=jaccard_matrix(knee_sites_w)
im=plot_jaccard_heatmap(axes[2],labels,jac_w,xlabels=short_lbls,ylabels=short_lbls)
plt.colorbar(im,ax=axes[2],label='Jaccard Similarity')
axes[2].set_title('Site Overlap (Jaccard) vs Weight Scenario')

plt.suptitle('Exp-2: Sensitivity to Noise Model Weights',fontsize=13,y=1.02)
plt.tight_layout(); plt.savefig(OUTPUT_DIR/'exp2_weight_sensitivity.png',bbox_inches='tight'); plt.show()
print('保存：exp2_weight_sensitivity.png')

# 图2-2：选频热图
freq=np.zeros(N_SUB)
for l in labels:
    freq += w_res[l][0][w_res[l][2]]
freq /= len(labels)
top_n=min(30,N_SUB); top_idx=np.argsort(-freq)[:top_n]
colors=['tab:red' if freq[i]>=0.8 else 'tab:orange' if freq[i]>=0.6 else 'tab:blue' for i in top_idx]
fig,ax=plt.subplots(figsize=(10,4),dpi=150)
ax.bar(range(top_n),freq[top_idx],color=colors)
ax.axhline(0.8,linestyle='--',color='tab:red',alpha=0.7,label='freq>=0.8 (stable)')
ax.axhline(0.6,linestyle='--',color='tab:orange',alpha=0.7,label='freq>=0.6')
ax.set_xticks(range(top_n)); ax.set_xticklabels([str(i) for i in top_idx],rotation=90,fontsize=7)
ax.set_xlabel('Candidate Site Index'); ax.set_ylabel('Selection Frequency across Weight Scenarios')
ax.set_title(f'Top-{top_n} Site Selection Frequency across All Weight Scenarios')
ax.legend(fontsize=9); ax.grid(True,alpha=0.3,axis='y')
plt.tight_layout(); plt.savefig(OUTPUT_DIR/'exp2_weight_site_freq.png',bbox_inches='tight'); plt.show()

n_stable=(freq>=0.8).sum()
print(f'选频>=80% 的核心站点数: {n_stable}  |  选频>=60%: {(freq>=0.6).sum()}')
pd.DataFrame({'label':labels,'w_far':[WEIGHT_SCENARIOS[l][0] for l in labels],
              'w_bld':[WEIGHT_SCENARIOS[l][1] for l in labels],
              'w_grn':[WEIGHT_SCENARIOS[l][2] for l in labels],
              'knee_demand':knee_demand_w,'knee_noise':knee_noise_w,'hv':hvs_w}
).to_csv(OUTPUT_DIR/'exp2_weight_summary.csv',index=False)
print('保存：exp2_weight_site_freq.png + exp2_weight_summary.csv')
"""))

# ── Cell 6: Exp3 run ────────────────────────────────────────────────────────
nb['cells'].append(md_cell('---\n## 实验三：NSGA-II 种群规模 & 迭代代数的影响'))
nb['cells'].append(code_cell(
"""POP_LIST=[50,80,120,160,200,320]
GEN_LIST=[50,100,150,200,300,400]
SEEDS=[0,1,2,3,4]
pop_res={}; gen_res={}; seed_res={}

print('=== 3a: 种群规模 ===')
for pop in POP_LIST:
    Xbin,metrics,ki,hv=run_nsga2(D_BASE,C_BASE,P_BASE,K_BASE,K=30,pop_size=pop,n_gen=200,seed=42)
    pop_res[pop]=(Xbin,metrics,ki,hv)
    print(f'  pop={pop:3d}  HV={hv:.4e}  knee_demand={metrics["total_demand"].iloc[ki]:.2f}  knee_noise={metrics["avg_noise"].iloc[ki]:.4f}')

print('\\n=== 3b: 迭代代数 ===')
for gen in GEN_LIST:
    Xbin,metrics,ki,hv=run_nsga2(D_BASE,C_BASE,P_BASE,K_BASE,K=30,pop_size=160,n_gen=gen,seed=42)
    gen_res[gen]=(Xbin,metrics,ki,hv)
    print(f'  gen={gen:3d}  HV={hv:.4e}  knee_demand={metrics["total_demand"].iloc[ki]:.2f}  knee_noise={metrics["avg_noise"].iloc[ki]:.4f}')

print('\\n=== 3c: 多随机种子 ===')
for sd in SEEDS:
    Xbin,metrics,ki,hv=run_nsga2(D_BASE,C_BASE,P_BASE,K_BASE,K=30,pop_size=160,n_gen=200,seed=sd)
    seed_res[sd]=(Xbin,metrics,ki,hv)
    print(f'  seed={sd}  HV={hv:.4e}  knee_demand={metrics["total_demand"].iloc[ki]:.2f}  knee_noise={metrics["avg_noise"].iloc[ki]:.4f}')
print('\\n✅ 实验三运行完成')
"""))

# ── Cell 7: Exp3 plots ──────────────────────────────────────────────────────
nb['cells'].append(code_cell(
"""def plot_param_sweep(param_list, results_dict, param_name, save_prefix):
    knee_demand=[results_dict[p][1]['total_demand'].iloc[results_dict[p][2]] for p in param_list]
    knee_noise =[results_dict[p][1]['avg_noise'].iloc[results_dict[p][2]]   for p in param_list]
    hvs        =[results_dict[p][3] for p in param_list]
    fig,axes=plt.subplots(1,3,figsize=(16,5),dpi=150)
    for p in param_list:
        Xbin,metrics,ki,_=results_dict[p]
        df_s=metrics.sort_values('avg_noise')
        axes[0].plot(df_s['avg_noise'],df_s['total_demand'],linewidth=2,label=f'{param_name}={p}')
        axes[0].scatter(metrics['avg_noise'].iloc[ki],metrics['total_demand'].iloc[ki],marker='*',s=160,zorder=5)
    axes[0].set_xlabel('Average Noise'); axes[0].set_ylabel('Total Demand')
    axes[0].set_title(f'Pareto Fronts (vary {param_name})')
    axes[0].legend(fontsize=8,ncol=2); axes[0].grid(True,alpha=0.3)
    axes[1].plot(param_list,knee_demand,marker='o',linewidth=2,label='Demand')
    ax2=axes[1].twinx()
    ax2.plot(param_list,knee_noise,marker='s',linewidth=2,linestyle='--',color='tab:orange',label='Noise')
    axes[1].set_xlabel(param_name); axes[1].set_ylabel('Total Demand @ Knee'); ax2.set_ylabel('Avg Noise @ Knee')
    axes[1].set_title(f'Knee Metrics vs {param_name}')
    l1,lb1=axes[1].get_legend_handles_labels(); l2,lb2=ax2.get_legend_handles_labels()
    axes[1].legend(l1+l2,lb1+lb2,fontsize=9); axes[1].grid(True,alpha=0.3)
    knee_sites={p:results_dict[p][0][results_dict[p][2]] for p in param_list}
    keys,mat=jaccard_matrix(knee_sites)
    im=plot_jaccard_heatmap(axes[2],keys,mat,xlabels=[f'{param_name}={p}' for p in param_list],
                            ylabels=[f'{param_name}={p}' for p in param_list])
    plt.colorbar(im,ax=axes[2],label='Jaccard Similarity')
    axes[2].set_title(f'Site Overlap (Jaccard) vs {param_name}')
    plt.suptitle(f'Sensitivity to {param_name} on Siting Results',fontsize=14,y=1.01)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/f'{save_prefix}_results.png',bbox_inches='tight'); plt.show()
    print(f'保存：{save_prefix}_results.png')
    return pd.DataFrame({param_name:param_list,'knee_demand':knee_demand,'knee_noise':knee_noise,'hv':hvs})

df_pop=plot_param_sweep(POP_LIST,pop_res,'pop_size','exp3a_pop')
df_pop.to_csv(OUTPUT_DIR/'exp3a_pop_summary.csv',index=False)
df_gen=plot_param_sweep(GEN_LIST,gen_res,'n_gen','exp3b_gen')
df_gen.to_csv(OUTPUT_DIR/'exp3b_gen_summary.csv',index=False)
"""))

nb['cells'].append(code_cell(
"""seed_demands=[seed_res[s][1]['total_demand'].iloc[seed_res[s][2]] for s in SEEDS]
seed_noises =[seed_res[s][1]['avg_noise'].iloc[seed_res[s][2]]   for s in SEEDS]
seed_hvs    =[seed_res[s][3] for s in SEEDS]

fig=plt.figure(figsize=(14,10),dpi=150)
gs=fig.add_gridspec(2,2,hspace=0.35,wspace=0.3)
ax1=fig.add_subplot(gs[0,0])
for sd in SEEDS:
    Xbin,metrics,ki,hv=seed_res[sd]
    df_s=metrics.sort_values('avg_noise')
    ax1.plot(df_s['avg_noise'],df_s['total_demand'],linewidth=1.8,alpha=0.8,label=f'seed={sd}')
    ax1.scatter(metrics['avg_noise'].iloc[ki],metrics['total_demand'].iloc[ki],marker='*',s=150,zorder=5)
ax1.set_xlabel('Average Noise'); ax1.set_ylabel('Total Demand')
ax1.set_title('Pareto Fronts across Seeds'); ax1.legend(fontsize=9); ax1.grid(True,alpha=0.3)

ax2=fig.add_subplot(gs[0,1])
ax2.boxplot([seed_demands,seed_noises,seed_hvs],tick_labels=['Total Demand','Avg Noise','HV'],
            showfliers=True,patch_artist=True)
for i,vals in enumerate([seed_demands,seed_noises,seed_hvs]):
    cv=np.std(vals)/(np.mean(vals)+1e-12)*100
    ax2.text(i+1,np.max(vals)*1.02,f'CV={cv:.1f}%',ha='center',va='bottom',fontsize=9)
ax2.set_title('Metric Distribution across Seeds (CV)'); ax2.grid(True,alpha=0.3,axis='y')

ax3=fig.add_subplot(gs[1,0])
knee_sites_s={sd:seed_res[sd][0][seed_res[sd][2]] for sd in SEEDS}
keys_s,jac_s=jaccard_matrix(knee_sites_s)
im=plot_jaccard_heatmap(ax3,SEEDS,jac_s,xlabels=[f'seed={s}' for s in SEEDS],ylabels=[f'seed={s}' for s in SEEDS])
plt.colorbar(im,ax=ax3,label='Jaccard Similarity'); ax3.set_title('Site Overlap (Jaccard) across Seeds')

ax4=fig.add_subplot(gs[1,1])
freq=np.zeros(N_CAND)
for sd in SEEDS:
    freq+=seed_res[sd][0][seed_res[sd][2]]
freq/=len(SEEDS)
top_n=min(30,N_CAND); top_idx=np.argsort(-freq)[:top_n]
colors=['tab:red' if freq[i]>=0.8 else 'tab:orange' if freq[i]>=0.6 else 'tab:blue' for i in top_idx]
ax4.bar(range(top_n),freq[top_idx],color=colors)
ax4.axhline(0.8,linestyle='--',color='tab:red',alpha=0.7,label='freq>=0.8')
ax4.axhline(0.6,linestyle='--',color='tab:orange',alpha=0.7,label='freq>=0.6')
ax4.set_xticks(range(top_n)); ax4.set_xticklabels([str(i) for i in top_idx],rotation=90,fontsize=7)
ax4.set_xlabel('Candidate Site Index'); ax4.set_ylabel('Selection Frequency')
ax4.set_title(f'Top-{top_n} Site Selection Frequency across Seeds')
ax4.legend(fontsize=8); ax4.grid(True,alpha=0.3,axis='y')
plt.suptitle('Exp-3c: Stability across Random Seeds (pop=160, gen=200, K=30)',fontsize=14)
plt.savefig(OUTPUT_DIR/'exp3c_seed_stability.png',bbox_inches='tight'); plt.show()

cv_d=np.std(seed_demands)/np.mean(seed_demands)*100
cv_n=np.std(seed_noises)/np.mean(seed_noises)*100
cv_h=np.std(seed_hvs)/np.mean(seed_hvs)*100
print(f'knee_demand CV={cv_d:.2f}%  knee_noise CV={cv_n:.2f}%  HV CV={cv_h:.1f}%')
pd.DataFrame({'seed':SEEDS,'knee_demand':seed_demands,'knee_noise':seed_noises,'hv':seed_hvs}
).to_csv(OUTPUT_DIR/'exp3c_seed_summary.csv',index=False)
print('保存：exp3c_seed_stability.png + exp3c_seed_summary.csv')
"""))

# ── Cell 8: 汇总表 ──────────────────────────────────────────────────────────
nb['cells'].append(md_cell('---\n## 汇总表'))
nb['cells'].append(code_cell(
"""rows=[]
for K in K_LIST:
    _,m,ki,hv=k_res[K]
    rows.append({'Experiment':'K','Parameter':f'K={K}',
                 'Knee Total Demand':round(m["total_demand"].iloc[ki],2),
                 'Knee Avg Noise':round(m["avg_noise"].iloc[ki],4),'Pareto HV':f'{hv:.3e}'})
for l in labels:
    _,m,ki,hv=w_res[l]
    rows.append({'Experiment':'Noise Weights','Parameter':l,
                 'Knee Total Demand':round(m["total_demand"].iloc[ki],2),
                 'Knee Avg Noise':round(m["avg_noise"].iloc[ki],4),'Pareto HV':f'{hv:.3e}'})
for pop in POP_LIST:
    _,m,ki,hv=pop_res[pop]
    rows.append({'Experiment':'pop_size','Parameter':f'pop={pop}',
                 'Knee Total Demand':round(m["total_demand"].iloc[ki],2),
                 'Knee Avg Noise':round(m["avg_noise"].iloc[ki],4),'Pareto HV':f'{hv:.3e}'})
for gen in GEN_LIST:
    _,m,ki,hv=gen_res[gen]
    rows.append({'Experiment':'n_gen','Parameter':f'gen={gen}',
                 'Knee Total Demand':round(m["total_demand"].iloc[ki],2),
                 'Knee Avg Noise':round(m["avg_noise"].iloc[ki],4),'Pareto HV':f'{hv:.3e}'})
master=pd.DataFrame(rows)
master.to_csv(OUTPUT_DIR/'master_sensitivity_table.csv',index=False)
print(master.to_string(index=False))
print(f'\\n✅ 全部结果已保存至 {OUTPUT_DIR}')
for f in sorted(OUTPUT_DIR.iterdir()):
    print(f'  {f.name}')
"""))

with open('/home/b5by/zhirong.b5by/work/willey revise/supplementary_experiments.ipynb','w') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print('notebook 写入完成')
