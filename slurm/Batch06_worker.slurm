#!/bin/bash
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/Batch06_%x_%j.out
#SBATCH --error=logs/Batch06_%x_%j.err
#SBATCH --export=NONE

set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"
source configs/project_env.sh

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

PY="$EEG_ROOT/.venv/bin/python"

echo "START: $(date)"
echo "NODE: $(hostname)"
echo "MODE: $1"

case "$1" in
    identity)
        "$PY" -s -u src/Batch06_feature_robustness.py identity
        ;;
    train)
        "$PY" -s -u src/Batch06_feature_robustness.py \
            train "$SLURM_ARRAY_TASK_ID"
        ;;
    report)
        "$PY" -s -u src/Batch06_feature_robustness.py report
        ;;
    *)
        exit 1
        ;;
esac

echo "END: $(date)"
