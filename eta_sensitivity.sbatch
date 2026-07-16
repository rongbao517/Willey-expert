#!/bin/bash
#SBATCH --job-name=eta_sens
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=sensitivity_figs/eta_sensitivity_%j.out
#SBATCH --error=sensitivity_figs/eta_sensitivity_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
python3.11 -u eta_sensitivity.py
