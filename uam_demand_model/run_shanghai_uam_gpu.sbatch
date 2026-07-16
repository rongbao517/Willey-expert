#!/bin/bash
#SBATCH --job-name=shanghai_uam
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise/uam_demand_model'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8

/opt/cray/pe/python/3.11.7/bin/python -u train_shanghai_uam_od.py \
    --epoch 20 \
    --patience 6 \
    --batchsize 64 \
    --lr 3e-4 \
    --epoch_offset 3 \
    --init_checkpoint "save/pred_shanghai_uam_od_ShanghaiUAM_1_1_30_260630230117/ShanghaiUAM_1.pt"
