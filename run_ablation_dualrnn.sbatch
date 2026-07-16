#!/bin/bash
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --job-name=ablation_dual
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_robustness/ablation_dual_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_robustness/ablation_dual_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
PY=/opt/cray/pe/python/3.11.7/bin/python

echo "=== Job started: $(date) ==="
$PY -u ablation_dualrnn.py
echo "=== Job finished: $(date) ==="
