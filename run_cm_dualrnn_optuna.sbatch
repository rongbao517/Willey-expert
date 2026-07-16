#!/bin/bash
#SBATCH --job-name=cm_dualrnn
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_cm_dualrnn/cm_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_cm_dualrnn/cm_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=/opt/cray/pe/python/3.11.7/bin/python

mkdir -p saved_models_cm_dualrnn

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME  GPU: $CUDA_VISIBLE_DEVICES"

$PY - <<'PRE'
import optuna, torch, sqlite3
print(f'optuna={optuna.__version__}  torch={torch.__version__}  sqlite3={sqlite3.sqlite_version}')
print(f'CUDA={torch.cuda.is_available()}')
if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))
PRE

$PY -u run_cm_dualrnn_optuna.py

echo "=== Job finished: $(date) ==="
