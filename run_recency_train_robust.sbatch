#!/bin/bash
#SBATCH --job-name=recency_robust
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_robustness/slurm_recency_robust_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_robustness/slurm_recency_robust_%j.err

set -euo pipefail
mkdir -p '/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness'
mkdir -p '/home/b5by/zhirong.b5by/work/willey revise/saved_models_agg_improved_v2'
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
PY=/opt/cray/pe/python/3.11.7/bin/python

echo "=== Job started: $(date)  Node: $(hostname) ==="
$PY -c "import torch; print('cuda:', torch.cuda.is_available()); \
        print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

$PY -u run_recency_train_robust.py

echo "=== Job finished: $(date) ==="
