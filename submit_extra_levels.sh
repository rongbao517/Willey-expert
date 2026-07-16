#!/bin/bash
#SBATCH --job-name=dragnet_rob
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey_revise_logs/extra_levels_%j.out

WORKDIR="/home/b5by/zhirong.b5by/work/willey revise"
PYTHON="/home/b5by/zhirong.b5by/work/LLM-EventToConstraint-main/.venv/bin/python"
SCRIPT="${WORKDIR}/run_extra_levels.py"

mkdir -p "${WORKDIR}/logs"
cd "${WORKDIR}"

echo "Node: $(hostname)"
echo "Time: $(date)"
$PYTHON -c "import torch; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available())"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

$PYTHON "$SCRIPT"
echo "Done at $(date)"
