#!/bin/bash
#SBATCH --job-name=uam_ft_c
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_ft_c_%j.out
#SBATCH --error=slurm_ft_c_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise/uam_demand_model'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8

/opt/cray/pe/python/3.11.7/bin/python -u train_shanghai_uam_od.py \
    --epoch 80 \
    --patience 20 \
    --batchsize 64 \
    --lr 3e-4 \
    --loss WeightedMSE \
    --epoch_offset 23 \
    --init_checkpoint "save/pred_shanghai_uam_od_ShanghaiUAM_1_1_30_260701051353/ShanghaiUAM_1.pt"
