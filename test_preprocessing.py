import ast, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler; from sklearn.metrics import f1_score
from torch.utils.data import Dataset, DataLoader

CKPT='/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn/dual_rnn_server_val_f1_macro_1.0000.pt'
CSV='/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def to_fixed(v,L):
    try: arr=[float(x) for x in ast.literal_eval(str(v))]
    except: arr=[]
    return np.asarray(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)),dtype=np.float32)

ckpt=torch.load(CKPT,map_location=DEVICE,weights_only=False); p=ckpt['params']; L=p['fixed_len']
df=pd.read_csv(CSV); df.columns=[str(c).strip() for c in df.columns]
df['_bl']=df['label'].map({0:0,1:1,2:1})
df=df.dropna(subset=['_bl','Traffic Congestion','Demand']).copy().reset_index(drop=True)
df['_bl']=df['_bl'].astype(int)
months=sorted(df['month'].unique())
tr_idx=df.index[df['month'].isin(set(months[:6]))].to_numpy()
te_idx=df.index[df['month'].isin(set(months[9:]))].to_numpy()
scaler=StandardScaler().fit(df.iloc[tr_idx][ckpt['static_cols']].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values)

class DS(Dataset):
    def __init__(self,idx):
        d=df.iloc[idx].copy().reset_index(drop=True)
        self.tc=np.stack([to_fixed(x,L) for x in d['Traffic Congestion']])
        self.dm=np.stack([to_fixed(x,L) for x in d['Demand']])
        self.st=scaler.transform(d[ckpt['static_cols']].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32))
        self.y=d['_bl'].astype(int).values
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return torch.tensor(self.tc[i]).unsqueeze(-1),torch.tensor(self.dm[i]).unsqueeze(-1),torch.tensor(self.st[i]),torch.tensor(self.y[i]).long()

static_dim=DS(te_idx).st.shape[1]

class M(nn.Module):
    def __init__(self):
        super().__init__()
        R=nn.LSTM if p['rnn_type']=='lstm' else nn.GRU
        kw=dict(num_layers=p['num_layers'],batch_first=True,bidirectional=p['bidirectional'],dropout=p['dropout'] if p['num_layers']>1 else 0.)
        self.rnn_tc=R(1,p['hidden_size'],**kw); self.rnn_dm=R(1,p['hidden_size'],**kw)
        rod=p['hidden_size']*(2 if p['bidirectional'] else 1)
        self.mlp=nn.Sequential(nn.Linear(rod*2+static_dim,p['mlp_hidden']),nn.ReLU(),nn.Dropout(p['dropout']),nn.Linear(p['mlp_hidden'],2))
    def forward(self,tc,dm,st): return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:],self.rnn_dm(dm)[0][:,-1,:],st],1))

model=M().to(DEVICE); model.load_state_dict(ckpt['model_state_dict']); model.eval()
loader=DataLoader(DS(te_idx),batch_size=256,shuffle=False)
print(f"Test set: {len(DS(te_idx))} samples | Device: {DEVICE}")

def impute(seq):
    s=seq.copy(); m=(s==0)
    if m.all() or not m.any(): return s
    idx=np.arange(len(s)); s[m]=np.interp(idx[m],idx[~m],s[~m]); return s

def clip_out(seq,n=3.):
    mu,std=seq.mean(),seq.std()
    return seq if std<1e-8 else np.clip(seq,mu-n*std,mu+n*std)

def prep(tc,dm):
    tc_o,dm_o=tc.clone().numpy(),dm.clone().numpy()
    for i in range(len(tc_o)):
        tc_o[i,:,0]=clip_out(impute(tc_o[i,:,0])); dm_o[i,:,0]=clip_out(impute(dm_o[i,:,0]))
    return torch.tensor(tc_o),torch.tensor(dm_o)

def miss(tc,dm,r,seed):
    rng=np.random.default_rng(seed); N,Ls,_=tc.shape; n=max(1,int(Ls*r))
    tc_o,dm_o=tc.clone(),dm.clone()
    for i in range(N):
        tc_o[i,rng.choice(Ls,n,replace=False),0]=0.; dm_o[i,rng.choice(Ls,n,replace=False),0]=0.
    return tc_o,dm_o

def outl(tc,dm,r,seed):
    rng=np.random.default_rng(seed); N,Ls,_=tc.shape; n=max(1,int(Ls*r))
    tc_o,dm_o=tc.clone(),dm.clone()
    for i in range(N):
        idx=rng.choice(Ls,n,replace=False); sg=rng.choice([-1.,1.],n)
        tc_o[i,idx,0]=torch.tensor(sg*5.,dtype=torch.float32)
        idx=rng.choice(Ls,n,replace=False); sg=rng.choice([-1.,1.],n)
        dm_o[i,idx,0]=torch.tensor(sg*5.,dtype=torch.float32)
    return tc_o,dm_o

@torch.no_grad()
def evl(cfn,use_prep=False):
    all_p,all_y=[],[]
    for tc,dm,st,y in loader:
        tc_c,dm_c=cfn(tc,dm)
        if use_prep: tc_c,dm_c=prep(tc_c,dm_c)
        prob=torch.softmax(model(tc_c.to(DEVICE),dm_c.to(DEVICE),st.to(DEVICE)),1)[:,1].cpu().numpy()
        all_p.append(prob); all_y.append(y.numpy())
    p_all=np.concatenate(all_p); yt=np.concatenate(all_y)
    return f1_score(yt,(p_all>=0.5).astype(int),average='macro',zero_division=0)

print("\nMissing Data — original model (0.998) + linear interpolation:")
print(f"{'Rate':>6}  {'No preprocess':>14}  {'+ Imputation':>13}  {'Δ':>7}")
for r in [0.0,0.1,0.2,0.3,0.5]:
    raw=np.mean([evl(lambda tc,dm,_r=r,s=i: miss(tc,dm,_r,s)) for i in range(10)])
    pre=np.mean([evl(lambda tc,dm,_r=r,s=i: miss(tc,dm,_r,s),use_prep=True) for i in range(10)])
    print(f"  {r:4.1f}   {raw:13.4f}   {pre:13.4f}   {pre-raw:+7.4f}")

print("\nPoint Outliers — original model (0.998) + 3σ clipping:")
print(f"{'Rate':>6}  {'No preprocess':>14}  {'+ Clipping':>13}  {'Δ':>7}")
for r in [0.0,0.05,0.10,0.20,0.30]:
    raw=np.mean([evl(lambda tc,dm,_r=r,s=i: outl(tc,dm,_r,s)) for i in range(10)])
    pre=np.mean([evl(lambda tc,dm,_r=r,s=i: outl(tc,dm,_r,s),use_prep=True) for i in range(10)])
    print(f"  {r:4.2f}   {raw:13.4f}   {pre:13.4f}   {pre-raw:+7.4f}")
print("Done.")
