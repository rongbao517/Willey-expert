#!/bin/bash
#SBATCH --job-name=stt_timesplit
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_st_timesplit/slurm_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_st_timesplit/slurm_%j.err

set -euo pipefail
mkdir -p '/home/b5by/zhirong.b5by/work/willey revise/saved_models_st_timesplit'
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
PY=/opt/cray/pe/python/3.11.7/bin/python

echo "=== Job started: $(date)  Node: $(hostname) ==="
$PY -c "import torch; print('cuda:', torch.cuda.is_available()); \
        print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
echo "Split: TIME SPLIT (train months 1-6, val 7-9, test 10-12)"
echo "Save dir: saved_models_st_timesplit (original saved_models_st_no_leak untouched)"

$PY -u - << 'PYEOF'
NEW_SAVE_DIR = "/home/b5by/zhirong.b5by/work/willey revise/saved_models_st_timesplit"

with open("run_st_transformer_no_leak.py") as f:
    code = f.read()

# 1. Patch SAVE_DIR
code = code.replace(
    'SAVE_DIR = "/home/b5by/zhirong.b5by/work/willey revise/saved_models_st_no_leak"',
    f'SAVE_DIR = "{NEW_SAVE_DIR}"'
)

# 2. Inject time-split function and replace the call in main()
time_split_func = '''
def split_time(df):
    """Time split: train months 1-6, val 7-9, test 10-12."""
    months = sorted(df["month"].unique().tolist())
    tr_m = set(months[:6]); va_m = set(months[6:9]); te_m = set(months[9:])
    tr = df[df["month"].isin(tr_m)].copy().reset_index(drop=True)
    va = df[df["month"].isin(va_m)].copy().reset_index(drop=True)
    te = df[df["month"].isin(te_m)].copy().reset_index(drop=True)
    print(f"Time split -- train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}")
    print(f"Row split -> train:{len(tr)} val:{len(va)} test:{len(te)}")
    print(f"Label counts train/val/test: "
          f"{[int((tr[\'_binary_label\']==c).sum()) for c in [0,1]]} "
          f"{[int((va[\'_binary_label\']==c).sum()) for c in [0,1]]} "
          f"{[int((te[\'_binary_label\']==c).sum()) for c in [0,1]]}")
    return tr, va, te
'''

# Insert time_split_func just before main()
code = code.replace('def main():', time_split_func + '\ndef main():')

# 3. Replace grid-split call in main() with time-split
old_split_block = '''    train_grids, val_grids, test_grids = split_grids_stratified(df)
    print(
        "Grid split sizes -> train:",
        len(train_grids),
        "val:",
        len(val_grids),
        "test:",
        len(test_grids),
        flush=True,
    )
    print(
        "Grid overlap train/val/test:",
        len(train_grids & val_grids),
        len(train_grids & test_grids),
        len(val_grids & test_grids),
        flush=True,
    )

    df_train = df[df[GRID_COL].isin(train_grids)].copy().reset_index(drop=True)
    df_val = df[df[GRID_COL].isin(val_grids)].copy().reset_index(drop=True)
    df_test = df[df[GRID_COL].isin(test_grids)].copy().reset_index(drop=True)
    print(
        "Row split sizes -> train:",
        len(df_train),
        "val:",
        len(df_val),
        "test:",
        len(df_test),
        flush=True,
    )
    print(
        "Label counts train/val/test:",
        np.bincount(df_train[BINARY_LABEL_COL], minlength=2).tolist(),
        np.bincount(df_val[BINARY_LABEL_COL], minlength=2).tolist(),
        np.bincount(df_test[BINARY_LABEL_COL], minlength=2).tolist(),
        flush=True,
    )'''

new_split_block = '''    df_train, df_val, df_test = split_time(df)'''

code = code.replace(old_split_block, new_split_block)

# 4. Fix checkpoint filename to reflect time split
code = code.replace(
    'best_st_transformer_no_leak_grid_split.pt',
    'best_st_transformer_timesplit.pt'
)
code = code.replace(
    'st_transformer_no_leak_training_history.csv',
    'st_transformer_timesplit_training_history.csv'
)

exec(compile(code, "run_st_transformer_no_leak.py", "exec"),
     {"__name__": "__main__"})
PYEOF

echo "=== Job finished: $(date) ==="
