#!/bin/bash
#SBATCH --job-name=uam_w5
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_w5_%j.out
#SBATCH --error=slurm_w5_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise/uam_demand_model'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8

/opt/cray/pe/python/3.11.7/bin/python -u train_shanghai_uam_od.py \
    --epoch 100 \
    --patience 20 \
    --batchsize 64 \
    --lr 1e-3 \
    --loss WeightedMSE \
    --loss_weight 5 \
    --output_bias_init -3.0
