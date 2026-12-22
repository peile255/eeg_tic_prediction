#!/bin/bash
#SBATCH --job-name=B07I2
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/B07I2_%j.out
#SBATCH --error=logs/B07I2_%j.err

set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"
source configs/project_env.sh

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

.venv/bin/python -s -u src/Batch07I2_compact.py
