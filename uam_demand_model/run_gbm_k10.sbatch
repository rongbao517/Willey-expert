#!/bin/bash
#SBATCH --job-name=gbm_k10
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=slurm_gbm_k10_%j.out
#SBATCH --error=slurm_gbm_k10_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise/uam_demand_model'
export OMP_NUM_THREADS=8

/opt/cray/pe/python/3.11.7/bin/python -u train_shanghai_od_gbm.py \
    --flowpath shanghai_od_zones_k10_30min_1channel.npz \
    --max_iter 200 --max_depth 6 --learning_rate 0.05
