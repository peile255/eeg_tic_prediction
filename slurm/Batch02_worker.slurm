#!/bin/bash
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/Batch02_%x_%j.out
#SBATCH --error=logs/Batch02_%x_%j.err
#SBATCH --export=NONE

set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"

unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "START: $(date)"
echo "NODE: $(hostname)"
echo "STAGE: $1"

"$HOME/eeg_tic_prediction/.venv/bin/python" \
    -s -u src/E03_E04_batch02.py "$1"

echo "END: $(date)"
