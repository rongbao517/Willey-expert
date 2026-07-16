#!/bin/bash
#SBATCH --job-name=seed_stability_recency
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey_revise_logs/seed_stability_recency_%j.out

WORKDIR="/home/b5by/zhirong.b5by/work/willey revise"
PYTHON="/home/b5by/zhirong.b5by/work/LLM-EventToConstraint-main/.venv/bin/python3"
SCRIPT="${WORKDIR}/seed_stability_recency.py"

mkdir -p /home/b5by/zhirong.b5by/work/willey_revise_logs

cd "${WORKDIR}"
echo "Node: $(hostname)"
echo "Time: $(date)"
$PYTHON -c "import torch; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available())"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

$PYTHON "$SCRIPT"
echo "Done at $(date)"
