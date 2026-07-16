#!/bin/bash
#SBATCH --job-name=agg_dgru
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=AGG-DGRU-Binary-output/agg_dgru_%j.out
#SBATCH --error=AGG-DGRU-Binary-output/agg_dgru_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

python3.11 - <<'PY'
import torch
print('Preflight torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA device count:', torch.cuda.device_count())
    print('CUDA device:', torch.cuda.get_device_name(0))
PY

python3.11 run_agg_dgru_server.py
