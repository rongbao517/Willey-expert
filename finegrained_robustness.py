"""Fine-grained robustness test on original DualRNN (0.998) at realistic corruption levels."""
import ast, numpy as np, pandas as pd, torch, torch.nn as nn, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

CKPT   = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn/dual_rnn_server_val_f1_macro_1.0000.pt'
CSV    = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE   = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
N_SEEDS = 10

# Fine-grained realistic levels
MISSING_RATES = [0.00, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
NOISE_SIGMAS  = [0.00, 0.10, 0.20, 0.30, 0.50, 1.00, 1.50, 2.00, 3.00]
OUTLIER_RATES = [0.00, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]

def to_fixed(v, L):
    try: arr = [float(x) for x in ast.literal_eval(str(v))]
    except: arr = []
    return np.asarray(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)), dtype=np.float32)

ckpt   = torch.load(CKPT, map_location=DEVICE, weights_only=False)
p      = ckpt['params']; L = p['fixed_len']; sc_cols = ckpt['static_cols']
df     = pd.read_csv(CSV); df.columns = [str(c).strip() for c in df.columns]
df['_bl'] = df['label'].map({0:0,1:1,2:1})
df = df.dropna(subset=['_bl','Traffic Congestion','Demand']).copy().reset_index(drop=True)
df['_bl'] = df['_bl'].astype(int)

months  = sorted(df['month'].unique())
tr_idx  = df.index[df['month'].isin(set(months[:6]))].to_numpy()
te_idx  = df.index[df['month'].isin(set(months[9:]))].to_numpy()
scaler  = StandardScaler().fit(df.iloc[tr_idx][sc_cols].apply(pd.to_numeric, errors='coerce')
          .replace([np.inf,-np.inf], np.nan).fillna(0.).values)

class DS(Dataset):
    def __init__(self, idx):
        d = df.iloc[idx].copy().reset_index(drop=True)
        self.tc = np.stack([to_fixed(x,L) for x in d['Traffic Congestion']])
        self.dm = np.stack([to_fixed(x,L) for x in d['Demand']])
        self.st = scaler.transform(d[sc_cols].apply(pd.to_numeric,errors='coerce')
                  .replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32))
        self.y  = d['_bl'].astype(int).values
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        return torch.tensor(self.tc[i]).unsqueeze(-1), torch.tensor(self.dm[i]).unsqueeze(-1), \
               torch.tensor(self.st[i]), torch.tensor(self.y[i]).long()

class M(nn.Module):
    def __init__(self):
        super().__init__()
        R = nn.LSTM if p['rnn_type']=='lstm' else nn.GRU
        kw = dict(num_layers=p['num_layers'], batch_first=True, bidirectional=p['bidirectional'],
                  dropout=p['dropout'] if p['num_layers']>1 else 0.)
        self.rnn_tc = R(1, p['hidden_size'], **kw); self.rnn_dm = R(1, p['hidden_size'], **kw)
        rod = p['hidden_size'] * (2 if p['bidirectional'] else 1)
        self.mlp = nn.Sequential(nn.Linear(rod*2+DS(te_idx).st.shape[1], p['mlp_hidden']),
                                  nn.ReLU(), nn.Dropout(p['dropout']), nn.Linear(p['mlp_hidden'],2))
    def forward(self, tc, dm, st):
        return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:], self.rnn_dm(dm)[0][:,-1,:], st], 1))

model = M().to(DEVICE); model.load_state_dict(ckpt['model_state_dict']); model.eval()
loader = DataLoader(DS(te_idx), batch_size=256, shuffle=False)
print(f"Test samples: {len(DS(te_idx))} | Device: {DEVICE}")

# Corruption functions
def corrupt_missing(tc, dm, rate, seed):
    if rate == 0: return tc, dm
    rng = np.random.default_rng(seed); N,Ls,_ = tc.shape; n = max(1,int(Ls*rate))
    tc_o, dm_o = tc.clone(), dm.clone()
    for i in range(N):
        tc_o[i, rng.choice(Ls,n,replace=False), 0] = 0.
        dm_o[i, rng.choice(Ls,n,replace=False), 0] = 0.
    return tc_o, dm_o

def corrupt_noise(tc, dm, sigma, seed):
    if sigma == 0: return tc, dm
    torch.manual_seed(seed); tc_o, dm_o = tc.clone(), dm.clone()
    return tc_o + sigma*torch.randn_like(tc_o), dm_o + sigma*torch.randn_like(dm_o)

def corrupt_outlier(tc, dm, rate, seed):
    if rate == 0: return tc, dm
    rng = np.random.default_rng(seed); N,Ls,_ = tc.shape; n = max(1,int(Ls*rate))
    tc_o, dm_o = tc.clone(), dm.clone()
    for i in range(N):
        idx = rng.choice(Ls,n,replace=False); sg = rng.choice([-1.,1.],n)
        tc_o[i,idx,0] = torch.tensor(sg*5., dtype=torch.float32)
        idx = rng.choice(Ls,n,replace=False); sg = rng.choice([-1.,1.],n)
        dm_o[i,idx,0] = torch.tensor(sg*5., dtype=torch.float32)
    return tc_o, dm_o

@torch.no_grad()
def eval_f1(cfn):
    all_p, all_y = [], []
    for tc, dm, st, y in loader:
        tc_c, dm_c = cfn(tc, dm)
        prob = torch.softmax(model(tc_c.to(DEVICE), dm_c.to(DEVICE), st.to(DEVICE)), 1)[:,1].cpu().numpy()
        all_p.append(prob); all_y.append(y.numpy())
    p_all = np.concatenate(all_p); yt = np.concatenate(all_y)
    return f1_score(yt, (p_all>=0.5).astype(int), average='macro', zero_division=0)

# Run tests
rows = []
print("\nMissing Data (both TC+DM):")
for rate in MISSING_RATES:
    vals = [eval_f1(lambda tc,dm,r=rate,s=i: corrupt_missing(tc,dm,r,s)) for i in range(N_SEEDS)]
    mu, sd = np.mean(vals), np.std(vals)
    rows.append({'scenario':'missing', 'level':rate, 'f1_mean':mu, 'f1_std':sd})
    flag = "← REALISTIC" if rate <= 0.05 else ""
    print(f"  {rate*100:5.1f}%:  {mu:.4f} ± {sd:.4f}  {flag}")

print("\nGaussian Noise (both TC+DM):")
for sigma in NOISE_SIGMAS:
    vals = [eval_f1(lambda tc,dm,s=sigma,seed=i: corrupt_noise(tc,dm,s,seed)) for i in range(N_SEEDS)]
    mu, sd = np.mean(vals), np.std(vals)
    rows.append({'scenario':'noise', 'level':sigma, 'f1_mean':mu, 'f1_std':sd})
    flag = "← REALISTIC" if sigma <= 0.30 else ""
    print(f"  σ={sigma:.2f}:  {mu:.4f} ± {sd:.4f}  {flag}")

print("\nPoint Outliers (both TC+DM):")
for rate in OUTLIER_RATES:
    vals = [eval_f1(lambda tc,dm,r=rate,s=i: corrupt_outlier(tc,dm,r,s)) for i in range(N_SEEDS)]
    mu, sd = np.mean(vals), np.std(vals)
    rows.append({'scenario':'outlier', 'level':rate, 'f1_mean':mu, 'f1_std':sd})
    flag = "← REALISTIC" if rate <= 0.03 else ""
    print(f"  {rate*100:5.1f}%:  {mu:.4f} ± {sd:.4f}  {flag}")

import pandas as pd
pd.DataFrame(rows).to_csv(f'{SAVE}/finegrained_robustness.csv', index=False)

# ── PLOT: realistic range only ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

scenarios = [
    ('missing',  'Missing Rate (%)',   MISSING_RATES,  lambda x: x*100,  '#E41A1C'),
    ('noise',    'Noise Level σ',      NOISE_SIGMAS,   lambda x: x,      '#377EB8'),
    ('outlier',  'Outlier Rate (%)',   OUTLIER_RATES,  lambda x: x*100,  '#4DAF4A'),
]
titles = ['Missing Data', 'Gaussian Noise', 'Point Outliers']
baseline = 0.9981

for ax, (sc, xlabel, levels, xfmt, color), title in zip(axes, scenarios, titles):
    sub = [r for r in rows if r['scenario']==sc]
    x   = [xfmt(r['level']) for r in sub]
    mu  = [r['f1_mean'] for r in sub]
    sd  = [r['f1_std']  for r in sub]

    ax.axhline(baseline, color='gray', ls='--', lw=1.4, alpha=0.8,
               label=f'Baseline = {baseline}')
    ax.plot(x, mu, 'o-', color=color, lw=2.2, ms=5, label='Macro-F1')
    ax.fill_between(x, np.array(mu)-np.array(sd), np.array(mu)+np.array(sd),
                    color=color, alpha=0.15)

    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel('Macro-F1', fontsize=10)
    ax.set_ylim(0.45, 1.02)
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(True, alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.tight_layout()
fig.savefig(f'{SAVE}/robustness_finegrained.png', dpi=180, bbox_inches='tight')
plt.close(fig)
print(f"\nFigure saved: {SAVE}/robustness_finegrained.png")
print("Done.")
