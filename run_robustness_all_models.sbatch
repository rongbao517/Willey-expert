#!/bin/bash
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=robust_all
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_robustness/robust_all_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_robustness/robust_all_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=/opt/cray/pe/python/3.11.7/bin/python

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME  GPU: $CUDA_VISIBLE_DEVICES"

$PY - <<'PREFLIGHT'
import torch
print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())
if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))
PREFLIGHT

$PY -u robustness_all_models.py

echo "=== Job finished: $(date) ==="
