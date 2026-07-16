#!/bin/bash
#SBATCH --job-name=agg_combined
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_agg_improved_v2/ablation_combined_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_agg_improved_v2/ablation_combined_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
PY=/opt/cray/pe/python/3.11.7/bin/python

echo "=== Job started: $(date)  Node: $(hostname) ==="
$PY -c "import torch; print('torch', torch.__version__, '  cuda:', torch.cuda.is_available()); \
        print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

$PY -u run_combined_only.py

echo "=== Job finished: $(date) ==="
