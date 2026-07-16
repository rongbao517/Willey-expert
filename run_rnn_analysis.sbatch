#!/bin/bash
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=model_comparison_results/rnn_analysis_%j.out
#SBATCH --error=model_comparison_results/rnn_analysis_%j.err

cd /home/b5by/zhirong.b5by/work/willey\ revise

python3 analyze_rnn_memory.py
