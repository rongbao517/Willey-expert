#!/bin/bash
#SBATCH --job-name=dragnet_shap_st
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey_revise_logs/shap_static_%j.out

WORKDIR="/home/b5by/zhirong.b5by/work/willey revise"
PYTHON="/home/b5by/zhirong.b5by/work/LLM-EventToConstraint-main/.venv/bin/python3"

mkdir -p /home/b5by/zhirong.b5by/work/willey_revise_logs
cd "${WORKDIR}"

echo "Node: $(hostname)  Time: $(date)"
$PYTHON -c "import torch; print('CUDA:', torch.cuda.is_available())"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PYTHON run_shap_static_beeswarm.py
echo "Done at $(date)"
