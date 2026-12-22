#!/bin/bash
#SBATCH --job-name=Batch04B
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/Batch04B_%j.out
#SBATCH --error=logs/Batch04B_%j.err

set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"

unset PYTHONPATH PYTHONHOME PYTHONUSERBASE

export PYTHONNOUSERSITE=1
export PATH="$HOME/eeg_tic_prediction/.venv/bin:$PATH"

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

export MPLCONFIGDIR="$HOME/eeg_tic_prediction/results/Batch04B/.mplconfig"

echo "========== JOB INFORMATION =========="
date
hostname

"$HOME/eeg_tic_prediction/.venv/bin/python" \
    -s -u src/Batch04B_statistical_validation.py

echo "========== JOB FINISHED =========="
date
