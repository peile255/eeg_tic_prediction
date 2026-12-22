#!/bin/bash
#SBATCH --job-name=Batch05
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/Batch05_%j.out
#SBATCH --error=logs/Batch05_%j.err

set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"

unset PYTHONPATH PYTHONHOME PYTHONUSERBASE

export PYTHONNOUSERSITE=1
export PATH="$PWD/.venv/bin:/usr/bin:/bin"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MPLCONFIGDIR="$PWD/results/Batch05/.mplconfig"

echo "========== JOB INFORMATION =========="
date
hostname

"$PWD/.venv/bin/python" -s -u \
    src/Batch05_temporal_validation.py

echo "========== JOB FINISHED =========="
date
