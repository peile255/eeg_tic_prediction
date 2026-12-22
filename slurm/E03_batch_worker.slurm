#!/bin/bash

#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --export=NONE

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

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "HOST: $(hostname)"
echo "JOB ID: $SLURM_JOB_ID"
echo "STAGE: $1"
echo "START: $(date)"

"$PYTHON" -s - <<'PY'
import sys
import site
import numpy
import pandas
import sklearn
import lightgbm

assert sys.version_info[:2] == (3, 12)
assert not site.ENABLE_USER_SITE

print("Python:", sys.version)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("Scikit-learn:", sklearn.__version__)
print("LightGBM:", lightgbm.__version__)
print("ENVIRONMENT VERIFICATION PASSED")
PY

"$PYTHON" -s -u \
    src/E03_B5D_B6_batch.py "$1"

echo "END: $(date)"
echo "STAGE COMPLETED: $1"
