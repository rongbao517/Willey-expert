#!/bin/bash
#SBATCH --job-name=fg_robust
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_robustness/fg_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_robustness/fg_%j.err
set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
echo "=== Started: $(date) ==="
/opt/cray/pe/python/3.11.7/bin/python -u finegrained_robustness.py
echo "=== Finished: $(date) ==="
