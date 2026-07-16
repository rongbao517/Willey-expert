#!/bin/bash
#SBATCH --job-name=dual_dummystatic
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_dual_rnn_dummystatic/slurm_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_dual_rnn_dummystatic/slurm_%j.err

set -euo pipefail
mkdir -p '/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn_dummystatic'
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
PY=/opt/cray/pe/python/3.11.7/bin/python

echo "=== Job started: $(date)  Node: $(hostname) ==="
echo "Script  : dual_rnn_binary_server_dummystatic.py"
echo "Split   : time split"
echo "Features: TC/DM sequences only (dummy static = 0)"
echo "Save dir: saved_models_dual_rnn_dummystatic  (original saved_models_dual_rnn untouched)"
$PY -c "import torch; print('cuda:', torch.cuda.is_available()); \
        print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

# Patch SAVE_DIR in-memory — original file and saved_models_dual_rnn are NOT touched
$PY -u - << 'PYEOF'
NEW_SAVE_DIR = "/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn_dummystatic"
OLD_SAVE_DIR = '"/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn"'

with open("dual_rnn_binary_server_dummystatic.py") as f:
    code = f.read()

# Replace only the SAVE_DIR assignment line (exact match)
code = code.replace(
    f'SAVE_DIR = {OLD_SAVE_DIR}',
    f'SAVE_DIR = "{NEW_SAVE_DIR}"'
)

exec(compile(code, "dual_rnn_binary_server_dummystatic.py", "exec"),
     {"__name__": "__main__"})
PYEOF

echo "=== Job finished: $(date) ==="
