#!/bin/bash
#SBATCH --job-name=uam_bal_k10
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_bal_k10_%j.out
#SBATCH --error=slurm_bal_k10_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise/uam_demand_model'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8

/opt/cray/pe/python/3.11.7/bin/python -u train_shanghai_uam_od.py \
    --epoch 150 \
    --patience 25 \
    --batchsize 64 \
    --lr 1e-3 \
    --n_node 10 \
    --flowpath shanghai_od_zones_balanced_k10_30min_1channel.npz \
    --adjpath shanghai_adj_matrix_zones_balanced_k10.csv \
    --loss WeightedMSE \
    --loss_weight 4.46 \
    --output_bias_init -1.1381
