#!/bin/bash
#SBATCH --job-name=E03_B1
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/E03_B1_%j.out
#SBATCH --error=logs/E03_B1_%j.err

set -euo pipefail

umask 077

ROOT="$HOME/eeg_tic_prediction"
PYTHON="$ROOT/.venv/bin/python"

cd "$ROOT"

unset PYTHONPATH
unset PYTHONHOME
unset PYTHONUSERBASE

export PYTHONNOUSERSITE=1
export PATH="$ROOT/.venv/bin:$PATH"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

echo "HOST: $(hostname)"
echo "START: $(date)"
echo "JOB ID: $SLURM_JOB_ID"

"$PYTHON" -s --version

"$PYTHON" -s - <<'PY'
import sys
import site
import numpy
import pandas
import sklearn

assert sys.version_info[:2] == (3, 12)
assert not site.ENABLE_USER_SITE
assert "/eeg_tic_prediction/.venv/" in pandas.__file__

print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("Scikit-learn:", sklearn.__version__)

print("ENVIRONMENT VERIFICATION PASSED")
PY

"$PYTHON" -s -m py_compile \
    src/E03_B1_normalization_verification.py

"$PYTHON" -s -u \
    src/E03_B1_normalization_verification.py \
    2>&1 | tee "logs/E03_B1_${SLURM_JOB_ID}_experiment.log"

echo "END: $(date)"
echo "E03-B1 SLURM JOB COMPLETED"
