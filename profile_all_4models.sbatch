#!/bin/bash
#SBATCH --job-name=profile_all_5models_v2
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=model_comparison_results/profile_all_5models_v2_%j.out
#SBATCH --error=model_comparison_results/profile_all_5models_v2_%j.err

set -euo pipefail

# Setup
mkdir -p /home/b5by/zhirong.b5by/work/'willey revise'/model_comparison_results
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

# Print environment
echo "=========================================="
echo "5-Model Profiling Job (v2 - Optimized)"
echo "=========================================="
python3.11 - <<'PY'
import torch
print(f'torch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB')
PY

echo "=========================================="
echo "Starting profiling..."
echo "=========================================="

# Run profiling
python3.11 profile_all_4models_v2.py

echo "=========================================="
echo "Profiling complete!"
echo "=========================================="
