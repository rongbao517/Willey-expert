#!/bin/bash
#SBATCH --job-name=dual_grp_split
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_dual_rnn_group_split/slurm_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_dual_rnn_group_split/slurm_%j.err

set -euo pipefail
mkdir -p '/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn_group_split'
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
PY=/opt/cray/pe/python/3.11.7/bin/python

echo "=== Job started: $(date)  Node: $(hostname) ==="
$PY -c "import torch; print('cuda:', torch.cuda.is_available()); \
        print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
$PY -u dual_rnn_binary_server_group_split.py
echo "=== Job finished: $(date) ==="
