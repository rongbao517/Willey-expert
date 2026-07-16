template = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_{name}_%j.out
#SBATCH --error=slurm_{name}_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise/uam_demand_model'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8

/opt/cray/pe/python/3.11.7/bin/python -u train_shanghai_uam_od.py \\
    --epoch 150 --patience 25 --batchsize 64 --lr 1e-3 \\
    --n_node 10 --channel 5 \\
    --flowpath shanghai_od_zones_k10_context_5channel.npz \\
    --adjpath shanghai_adj_matrix_zones_k10.csv \\
    --loss WeightedMSE --loss_weight 4.57 --output_bias_init -1.1418 \\
    --seed {seed}
"""
for seed in [100, 200, 300, 400, 500]:
    name = f"k10ctx_s{seed}"
    with open(f"run_{name}.sbatch", "w") as f:
        f.write(template.format(name=name, seed=seed))
    print("wrote", name)
