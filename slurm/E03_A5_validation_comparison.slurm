#!/bin/bash
#SBATCH --job-name=E03_A5
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/E03_A5_%j.out
#SBATCH --error=logs/E03_A5_%j.err

set -euo pipefail

umask 077

ROOT="$HOME/eeg_tic_prediction"
ENV_DIR="$ROOT/.venv"
PYTHON="$ENV_DIR/bin/python"

cd "$ROOT"

unset PYTHONPATH
unset PYTHONHOME
unset PYTHONUSERBASE

export PYTHONNOUSERSITE=1
export PATH="$ENV_DIR/bin:$PATH"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

echo "=========================================="
echo "E03-A5 VALIDATION PROTOCOL COMPARISON"
echo "=========================================="

echo "HOST: $(hostname)"
echo "START: $(date)"
echo "JOB ID: $SLURM_JOB_ID"
echo "PYTHON: $PYTHON"

test -x "$PYTHON"

"$PYTHON" -s --version

"$PYTHON" -s - <<'PY'
import sys
import site
import numpy
import pandas
import dateutil
import sklearn
import lightgbm

print("Python executable:", sys.executable)
print("User site enabled:", site.ENABLE_USER_SITE)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("Scikit-learn:", sklearn.__version__)
print("LightGBM:", lightgbm.__version__)
print("Pandas path:", pandas.__file__)

assert sys.version_info[:2] == (3, 12)
assert "/eeg_tic_prediction/.venv/" in pandas.__file__
assert "/eeg_tic_prediction/.venv/" in dateutil.__file__
assert not site.ENABLE_USER_SITE

print("ENVIRONMENT VERIFICATION PASSED")
PY

"$PYTHON" -s -m py_compile \
    src/E03_A5_validation_comparison.py

echo "SCRIPT VALIDATION PASSED"

"$PYTHON" -s -u \
    src/E03_A5_validation_comparison.py \
    2>&1 | tee "logs/E03_A5_${SLURM_JOB_ID}_experiment.log"

echo "END: $(date)"
echo "E03-A5 SLURM JOB COMPLETED"
