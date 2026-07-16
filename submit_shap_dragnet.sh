#!/bin/bash
#SBATCH --job-name=dragnet_shap
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey_revise_logs/shap_dragnet_%j.out

WORKDIR="/home/b5by/zhirong.b5by/work/willey revise"
PYTHON="/home/b5by/zhirong.b5by/work/LLM-EventToConstraint-main/.venv/bin/python3"
SCRIPT="${WORKDIR}/run_shap_dragnet.py"

mkdir -p /home/b5by/zhirong.b5by/work/willey_revise_logs

cd "${WORKDIR}"
echo "Node: $(hostname)"
echo "Time: $(date)"
$PYTHON -c "import torch; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available())"
$PYTHON -c "import shap; print('shap', shap.__version__)"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

$PYTHON "$SCRIPT"
echo "Done at $(date)"
