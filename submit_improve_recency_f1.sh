#!/bin/bash
#SBATCH --job-name=improve_recency_f1
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey_revise_logs/improve_recency_f1_%j.out

WORKDIR="/home/b5by/zhirong.b5by/work/willey revise"
PYTHON="/home/b5by/zhirong.b5by/work/LLM-EventToConstraint-main/.venv/bin/python3"
SCRIPT="${WORKDIR}/improve_recency_f1.py"

mkdir -p /home/b5by/zhirong.b5by/work/willey_revise_logs

cd "${WORKDIR}"
echo "Node: $(hostname)"
echo "Time: $(date)"
$PYTHON -c "import torch; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available())"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

$PYTHON "$SCRIPT"
echo "Done at $(date)"
