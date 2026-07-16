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
    --n_node 8 \\
    --flowpath shanghai_od_zones_k8_30min_1channel.npz \\
    --adjpath shanghai_adj_matrix_zones_k8.csv \\
    --loss WeightedMSE --output_bias_init -0.9249 \\
    {extra}
"""

configs = [
    ("k8_seed100", "--loss_weight 4.29 --seed 100"),   # reproduce baseline
    ("k8_seed200", "--loss_weight 4.29 --seed 200"),   # stability check
    ("k8_seed300", "--loss_weight 4.29 --seed 300"),   # stability check
    ("k8_w2",      "--loss_weight 2 --seed 100"),
    ("k8_w6",      "--loss_weight 6 --seed 100"),
    ("k8_w8",      "--loss_weight 8 --seed 100"),
    ("k8_2blocks", "--loss_weight 4.29 --seed 100 --num_blocks 2"),
]
for name, extra in configs:
    with open(f"run_{name}.sbatch", "w") as f:
        f.write(template.format(name=name, extra=extra))
    print("wrote", f"run_{name}.sbatch")
