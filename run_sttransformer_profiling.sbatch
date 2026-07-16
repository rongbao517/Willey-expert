#!/bin/bash
#SBATCH --job-name=stt_profile
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=STTransformer-Binary-output/stt_profile_%j.out
#SBATCH --error=STTransformer-Binary-output/stt_profile_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

python3.11 - <<'PY'
import torch
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
PY

python3.11 run_sttransformer_profiling.py
