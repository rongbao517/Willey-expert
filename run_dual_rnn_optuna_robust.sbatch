#!/bin/bash
#SBATCH --job-name=dualrnn_optuna_robust
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_dual_rnn_optuna_robust/dual_rnn_optuna_robust_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_dual_rnn_optuna_robust/dual_rnn_optuna_robust_%j.err

set -euo pipefail
cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=/opt/cray/pe/python/3.11.7/bin/python

mkdir -p saved_models_dual_rnn_optuna_robust

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME"
echo "GPU: $CUDA_VISIBLE_DEVICES"

$PY - <<'PREFLIGHT'
import optuna, pandas, torch, sqlite3, sklearn
print('optuna:', optuna.__version__, '| torch:', torch.__version__, '| sqlite3:', sqlite3.sqlite_version)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA device:', torch.cuda.get_device_name(0))
PREFLIGHT

$PY -u 'dual_rnn_optuna_robust(1).py'

echo "=== Job finished: $(date) ==="
