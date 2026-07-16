#!/bin/bash
#SBATCH --job-name=st_noleak
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=saved_models_st_no_leak/st_noleak_%j.out
#SBATCH --error=saved_models_st_no_leak/st_noleak_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=/opt/cray/pe/python/3.11.7/bin/python

$PY - <<'PY'
import torch
print('Python preflight OK')
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA device:', torch.cuda.get_device_name(0))
PY

$PY -u run_st_transformer_no_leak.py
