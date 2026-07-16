#!/bin/bash
#SBATCH --job-name=grid_split_v3
#SBATCH --gpus=1
#SBATCH --time=10:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/grid_split_results/slurm_v3_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/grid_split_results/slurm_v3_%j.err

set -euo pipefail
mkdir -p '/home/b5by/zhirong.b5by/work/willey revise/grid_split_results'
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
PY=/opt/cray/pe/python/3.11.7/bin/python

echo "=== Job started: $(date)  Node: $(hostname) ==="
$PY -c "import torch; print('torch', torch.__version__, '  cuda:', torch.cuda.is_available()); \
        print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
$PY -c "import torch_geometric; print('PyG:', torch_geometric.__version__)"

$PY -u run_grid_split_eval_v3.py

echo "=== Job finished: $(date) ==="
