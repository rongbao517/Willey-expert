#!/bin/bash
#SBATCH --job-name=analyze_lstm_mem
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=model_comparison_results/analyze_lstm_%j.out
#SBATCH --error=model_comparison_results/analyze_lstm_%j.err

# 加载 PyTorch 模块
module load pytorch/2.6.0-cuda12

cd "/home/b5by/zhirong.b5by/work/willey revise"

echo "Running LSTM Memory Analysis..."
python3 analyze_lstm_memory.py

echo "✓ Analysis complete!"
