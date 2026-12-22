#!/bin/bash
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --export=NONE

set -euo pipefail

cd "$HOME/eeg_tic_prediction"
source configs/project_env.sh

umask 077

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

MODE="$1"

echo "START: $(date)"
echo "HOST: $(hostname)"
echo "MODE: $MODE"

if [ "$MODE" = "AUDIT" ]; then

    "$HOME/eeg_tic_prediction/.venv/bin/python" \
        -s -u src/Batch07I_audit.py \
        AUDIT "$SLURM_ARRAY_TASK_ID"

else

    "$HOME/eeg_tic_prediction/.venv/bin/python" \
        -s -u src/Batch07I_audit.py "$MODE"

fi

echo "END: $(date)"
