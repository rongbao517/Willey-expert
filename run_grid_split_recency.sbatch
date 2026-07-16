#!/bin/bash
#SBATCH --job-name=grid_recency
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/grid_split_results/slurm_recency_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/grid_split_results/slurm_recency_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
PY=/opt/cray/pe/python/3.11.7/bin/python

echo "=== Job started: $(date)  Node: $(hostname) ==="
$PY -c "import torch; print('cuda:', torch.cuda.is_available(), \
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
$PY -u run_grid_split_recency.py
echo "=== Job finished: $(date) ==="
