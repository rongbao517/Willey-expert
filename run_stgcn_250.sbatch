#!/bin/bash
#SBATCH --job-name=stgcn250
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=saved_models_stgcn_250/stgcn250_%j.out
#SBATCH --error=saved_models_stgcn_250/stgcn250_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8
/opt/cray/pe/python/3.11.7/bin/python -u run_stgcn_250.py
