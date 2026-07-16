from pathlib import Path
import ast
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

CSV = Path('/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv')
LABEL_MAP = {0:0, 1:1, 2:1}
LAT_COL = 'Latitude'
LON_COL_CANDIDATES = ['Longtitude','Longitude']
GRID_COL = 'Grid ID'
MONTH_COL = 'month'
LABEL_COL = 'label'
SEQ_COL_TC = 'Traffic Congestion'
SEQ_COL_DM = 'Demand'
BINARY_LABEL_COL = '_binary_label'
TEST_SIZE = 0.2
VAL_SIZE = 0.2

def resolve_lon_col(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError('no lon')

def metrics(y, pred):
    return {
        'acc': accuracy_score(y,pred),
        'balanced_acc': balanced_accuracy_score(y,pred),
        'f1_0': f1_score(y,pred,pos_label=0,zero_division=0),
        'f1_pos': f1_score(y,pred,pos_label=1,zero_division=0),
        'f1_macro': f1_score(y,pred,average='macro',zero_division=0),
    }

def majority(vals):
    vals = np.asarray(vals, dtype=int)
    counts = np.bincount(vals, minlength=2)
    return int(np.argmax(counts))

def parse_list_like(value):
    if isinstance(value, list): return value
    if isinstance(value, np.ndarray): return value.tolist()
    try: return ast.literal_eval(str(value))
    except Exception: return []

def seq_mean(value):
    arr = [float(v) for v in parse_list_like(value)]
    return float(np.mean(arr)) if arr else 0.0

df = pd.read_csv(CSV)
df.columns = [str(c).strip() for c in df.columns]
lon_col = resolve_lon_col(df)
df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)
dup = df.duplicated([GRID_COL, MONTH_COL]).sum()
if dup:
    df = df.drop_duplicates([GRID_COL, MONTH_COL], keep='first').reset_index(drop=True)
months = sorted(df[MONTH_COL].dropna().unique().tolist())
n_test = max(1, int(np.ceil(len(months)*TEST_SIZE)))
n_val = max(1, int(np.ceil(len(months)*VAL_SIZE)))
test_months = set(months[-n_test:])
val_months = set(months[-(n_test+n_val):-n_test])
train_months = set(months[:-(n_test+n_val)])
train = df[df[MONTH_COL].isin(train_months)].copy()
val = df[df[MONTH_COL].isin(val_months)].copy()
test = df[df[MONTH_COL].isin(test_months)].copy()

print('rows:', len(df), 'duplicates_removed:', int(dup))
print('months:', months)
print('train_months:', sorted(train_months), 'val_months:', sorted(val_months), 'test_months:', sorted(test_months))
print('split sizes:', len(train), len(val), len(test))
print('label counts all/train/val/test:',
      np.bincount(df[BINARY_LABEL_COL], minlength=2).tolist(),
      np.bincount(train[BINARY_LABEL_COL], minlength=2).tolist(),
      np.bincount(val[BINARY_LABEL_COL], minlength=2).tolist(),
      np.bincount(test[BINARY_LABEL_COL], minlength=2).tolist())

train_grids = set(train[GRID_COL])
val_grids = set(val[GRID_COL])
test_grids = set(test[GRID_COL])
print('unique grids all/train/val/test:', df[GRID_COL].nunique(), train[GRID_COL].nunique(), val[GRID_COL].nunique(), test[GRID_COL].nunique())
print('grid overlap train-test:', len(train_grids & test_grids), 'of test grids', len(test_grids))
print('grid overlap train-val:', len(train_grids & val_grids), 'of val grids', len(val_grids))

# Label stability per grid
stab = df.groupby(GRID_COL)[BINARY_LABEL_COL].agg(['nunique','count','mean'])
print('\nLabel stability by grid:')
print('constant binary-label grids:', int((stab['nunique']==1).sum()), '/', len(stab), f"({(stab['nunique']==1).mean():.4%})")
print('non-constant grids:', int((stab['nunique']>1).sum()))
print('grid label nunique counts:', stab['nunique'].value_counts().sort_index().to_dict())

orig_stab = df.groupby(GRID_COL)[LABEL_COL].agg(['nunique','count'])
print('constant original-label grids:', int((orig_stab['nunique']==1).sum()), '/', len(orig_stab), f"({(orig_stab['nunique']==1).mean():.4%})")
print('original label nunique counts:', orig_stab['nunique'].value_counts().sort_index().to_dict())

# Baseline: global train majority
maj_global = majority(train[BINARY_LABEL_COL])
for name, split in [('val', val), ('test', test)]:
    pred = np.full(len(split), maj_global, dtype=int)
    print(f'\nGlobal majority baseline on {name}:', metrics(split[BINARY_LABEL_COL], pred))
    print(confusion_matrix(split[BINARY_LABEL_COL], pred, labels=[0,1]))

# Baseline: per-grid train majority predicts future months of same grid
train_majority_by_grid = train.groupby(GRID_COL)[BINARY_LABEL_COL].agg(majority).to_dict()
for name, split in [('val', val), ('test', test)]:
    pred = split[GRID_COL].map(train_majority_by_grid).fillna(maj_global).astype(int).to_numpy()
    true = split[BINARY_LABEL_COL].to_numpy()
    print(f'\nPer-grid train-majority baseline on {name}:', metrics(true, pred))
    print(confusion_matrix(true, pred, labels=[0,1]))
    print(classification_report(true, pred, digits=4, zero_division=0))

# Baseline: month 6 label directly predicts future labels for each grid
last_train_month = max(train_months)
last_label_by_grid = train[train[MONTH_COL] == last_train_month].set_index(GRID_COL)[BINARY_LABEL_COL].to_dict()
for name, split in [('val', val), ('test', test)]:
    pred = split[GRID_COL].map(last_label_by_grid).fillna(maj_global).astype(int).to_numpy()
    true = split[BINARY_LABEL_COL].to_numpy()
    print(f'\nPer-grid month-{last_train_month} label baseline on {name}:', metrics(true, pred))
    print(confusion_matrix(true, pred, labels=[0,1]))

# Static-only baselines excluding Grid ID but including coordinates/month/weather as notebook does.
static_cols = [LAT_COL, lon_col, 'Area Type', 'Dist_km', 'Avg_House_Price', 'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h', 'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
static_cols = [c for c in static_cols if c in df.columns]
Xtr = train[static_cols].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan).fillna(0.0)
Xte = test[static_cols].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan).fillna(0.0)
ytr = train[BINARY_LABEL_COL].to_numpy(); yte = test[BINARY_LABEL_COL].to_numpy()
rf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1, max_depth=None)
rf.fit(Xtr, ytr)
pred = rf.predict(Xte)
print('\nRandomForest static-only baseline on test:', metrics(yte, pred))
print(confusion_matrix(yte, pred, labels=[0,1]))

logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced'))
logit.fit(Xtr, ytr)
pred = logit.predict(Xte)
print('\nLogistic static-only baseline on test:', metrics(yte, pred))
print(confusion_matrix(yte, pred, labels=[0,1]))

# Dynamic mean features baseline: simple summary of sequences + static
for frame in [train, test]:
    frame['_tc_mean'] = frame[SEQ_COL_TC].map(seq_mean)
    frame['_dm_mean'] = frame[SEQ_COL_DM].map(seq_mean)
feat_cols = static_cols + ['_tc_mean','_dm_mean']
Xtr2 = train[feat_cols].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan).fillna(0.0)
Xte2 = test[feat_cols].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan).fillna(0.0)
rf2 = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1)
rf2.fit(Xtr2, ytr)
pred = rf2.predict(Xte2)
print('\nRandomForest static + seq means baseline on test:', metrics(yte, pred))
print(confusion_matrix(yte, pred, labels=[0,1]))

print('\nTop RF static importances:')
imp = pd.Series(rf.feature_importances_, index=static_cols).sort_values(ascending=False)
print(imp.head(10).to_string())