#!/bin/bash
#SBATCH --job-name=agg_v2
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_agg_improved_v2/agg_v2_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_agg_improved_v2/agg_v2_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=/opt/cray/pe/python/3.11.7/bin/python

mkdir -p saved_models_agg_improved_v2

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME  GPU: $CUDA_VISIBLE_DEVICES"

$PY -u run_agg_dgru_improved_v2.py

echo "=== Job finished: $(date) ==="
