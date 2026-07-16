#!/bin/bash
#SBATCH --job-name=od_gru_seeds
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_od_gru_seeds_%j.out
#SBATCH --error=slurm_od_gru_seeds_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise/uam_demand_model'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8

for seed in 100 200 300 400; do
    /opt/cray/pe/python/3.11.7/bin/python -u train_shanghai_od_gru.py \
        --flowpath shanghai_od_zones_k10_30min_1channel.npz \
        --epoch 150 --patience 25 --seed $seed
done

# also try a larger hidden size
/opt/cray/pe/python/3.11.7/bin/python -u train_shanghai_od_gru.py \
    --flowpath shanghai_od_zones_k10_30min_1channel.npz \
    --epoch 150 --patience 25 --seed 100 --hidden 128
