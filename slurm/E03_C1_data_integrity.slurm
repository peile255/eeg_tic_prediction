#!/bin/bash
#SBATCH --job-name=E03_C1
#SBATCH --partition=aoraki
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/E03_C1_%j.out
#SBATCH --error=logs/E03_C1_%j.err
#SBATCH --export=NONE

set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"

unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1

echo "START: $(date)"
echo "NODE: $(hostname)"

"$HOME/eeg_tic_prediction/.venv/bin/python" \
    -s -u src/E03_C1_data_integrity.py

echo "END: $(date)"
