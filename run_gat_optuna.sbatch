#!/bin/bash
#SBATCH --job-name=gat_optuna
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_gat_optuna/gat_optuna_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_gat_optuna/gat_optuna_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=/opt/cray/pe/python/3.11.7/bin/python

mkdir -p saved_models_gat_optuna

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME  GPU: $CUDA_VISIBLE_DEVICES"

$PY - <<'PREFLIGHT'
import torch, torch_geometric, optuna
print(f'torch={torch.__version__}  pyg={torch_geometric.__version__}  optuna={optuna.__version__}')
print(f'CUDA={torch.cuda.is_available()}')
if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))
PREFLIGHT

$PY -u run_gat_optuna.py

echo "=== Job finished: $(date) ==="
