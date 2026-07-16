#!/bin/bash
#SBATCH --job-name=agg_post
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=saved_models/agg_post_%j.out
#SBATCH --error=saved_models/agg_post_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
python3.11 -u postprocess_agg_dgru.py
