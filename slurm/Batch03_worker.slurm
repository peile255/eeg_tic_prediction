#!/bin/bash
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/Batch03_%x_%j.out
#SBATCH --error=logs/Batch03_%x_%j.err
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

case "$1" in
    prepare)
        "$PY" -s -u src/Batch03_extended.py prepare
        ;;
    train)
        "$PY" -s -u src/Batch03_extended.py \
            train "$SLURM_ARRAY_TASK_ID"
        ;;
    aggregate)
        "$PY" -s -u src/Batch03_extended.py aggregate
        ;;
esac

echo "END: $(date)"
