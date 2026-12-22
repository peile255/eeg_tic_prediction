#!/bin/bash
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/Batch04A_%x_%j.out
#SBATCH --error=logs/Batch04A_%x_%j.err
#SBATCH --export=NONE

set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"

unset PYTHONPATH PYTHONHOME PYTHONUSERBASE

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

PY="$HOME/eeg_tic_prediction/.venv/bin/python"

echo "START: $(date)"
echo "NODE: $(hostname)"

if [ "$1" = "train" ]; then
    "$PY" -s -u src/Batch04A_generalization.py \
        train "$SLURM_ARRAY_TASK_ID"
else
    "$PY" -s -u src/Batch04A_generalization.py \
        aggregate
fi

echo "END: $(date)"
