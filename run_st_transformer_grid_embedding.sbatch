#!/bin/bash
#SBATCH --job-name=st_gridemb
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=saved_models_st_grid_embedding/st_gridemb_%j.out
#SBATCH --error=saved_models_st_grid_embedding/st_gridemb_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8

/opt/cray/pe/python/3.11.7/bin/python - <<'PY'
import torch
print('Python preflight OK')
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA device:', torch.cuda.get_device_name(0))
PY

/opt/cray/pe/python/3.11.7/bin/python -u run_st_transformer_grid_split_with_embedding.py
