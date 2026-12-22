#!/bin/bash
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --export=NONE

set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"
source configs/project_env.sh

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

.venv/bin/python -s -u \
    src/Batch09_final_report.py
