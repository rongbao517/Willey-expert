#!/bin/bash
#SBATCH --job-name=lstm_analysis
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:05:00
#SBATCH --output=model_comparison_results/lstm_analysis_%j.out
#SBATCH --error=model_comparison_results/lstm_analysis_%j.err

set -euo pipefail

cd '/home/b5by/zhirong.b5by/work/willey revise'
export MPLBACKEND=Agg

python3 analyze_lstm_simple.py
