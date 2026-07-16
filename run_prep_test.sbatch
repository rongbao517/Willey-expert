#!/bin/bash
#SBATCH --job-name=prep_test
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_robustness/prep_test_%j.out
#SBATCH --error=/home/b5by/zhirong.b5by/work/willey\ revise/saved_models_robustness/prep_test_%j.err
cd '/home/b5by/zhirong.b5by/work/willey revise'
/opt/cray/pe/python/3.11.7/bin/python -u test_preprocessing.py
